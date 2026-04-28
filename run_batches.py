#!/usr/bin/env python
# Batch runner: lazily generate distributions per-batch, profile with nsys, plot octree output, clean up between batches.

import glob as globmod
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import h5py as h5
import numpy as np

from dist_helpers import (
    _dist_name, _format_particle_count, _format_scale, _format_rotation,
    _rotation_matrix, perturb,
)

BUILD_DIR = Path("build")
PCA_BINARY = BUILD_DIR / "src" / "pca"
NSYS_BINARY = Path(shutil.which("nsys") or "/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/profilers/Nsight_Systems/bin/nsys")
PARTICLES_H5 = Path("particles.h5")
OUTPUTS_DIR = Path("outputs")
PLOT_SCRIPT = Path("scripts/plot_domain_octree.py")

# FlameGraph scripts: https://github.com/brendangregg/FlameGraph
FLAMEGRAPH_DIR = Path.home() / "FlameGraph"
STACKCOLLAPSE_PL = FLAMEGRAPH_DIR / "stackcollapse-perf.pl"
FLAMEGRAPH_PL = FLAMEGRAPH_DIR / "flamegraph.pl"


def _resolve_mpi_launcher():
    """Return (launcher, np_flag) for mpirun / mpiexec.

    We deliberately do NOT fall back to srun: the HPC-X Open MPI on Delta is
    not built with SLURM PMI/PMIx support, so direct `srun build/src/pca` aborts
    in MPI_Init. Load the MPI module (e.g. `module load nvhpc-hpcx-cuda12/25.3`)
    so mpirun is on PATH.
    """
    for launcher, flag in (("mpirun", "-np"), ("mpiexec", "-np")):
        found = shutil.which(launcher)
        if found:
            return found, flag
    return None, None


# CMake defaults (mirror CMakeLists.txt). Used as a fallback if CMakeCache.txt
# is missing or predates the PCA_SFC_KIND / PCA_KEY_BITS flags.
_DEFAULT_SFC_KIND = "hilbert"
_DEFAULT_KEY_BITS = "64"


# Read PCA_SFC_KIND and PCA_KEY_BITS from the CMake cache so output folders
# reflect the SFC and key width the linked binary was actually built with.
def _read_build_config(build_dir=BUILD_DIR):
    cache = Path(build_dir) / "CMakeCache.txt"
    sfc_kind = _DEFAULT_SFC_KIND
    key_bits = _DEFAULT_KEY_BITS
    if not cache.exists():
        print(f"  WARNING: {cache} not found; "
              f"assuming {sfc_kind}/{key_bits}-bit keys for output paths")
        return sfc_kind, key_bits
    try:
        text = cache.read_text()
    except OSError as e:
        print(f"  WARNING: could not read {cache}: {e}; "
              f"assuming {sfc_kind}/{key_bits}-bit keys for output paths")
        return sfc_kind, key_bits
    m_kind = re.search(r'^PCA_SFC_KIND(?::[^=]+)?=(.+)$', text, re.MULTILINE)
    m_bits = re.search(r'^PCA_KEY_BITS(?::[^=]+)?=(.+)$', text, re.MULTILINE)
    if m_kind:
        sfc_kind = m_kind.group(1).strip().lower()
    if m_bits:
        key_bits = m_bits.group(1).strip()
    return sfc_kind, key_bits


# Derive hierarchical folder path from a distribution name.
# Layout: outputs/<dist>/<sfc>_<bits>/<scale>/<n>/<num_gpus>
def _name_to_folder(name, num_gpus, sfc_kind, key_bits):
    sfc_seg = f"{sfc_kind}_{key_bits}"
    gpu_seg = f"{num_gpus}_gpus"
    match = re.match(r'^(.+?)_(s[^_]+)_(n.+)$', name)
    if match:
        dist_part, scale_part, n_part = match.groups()
        return OUTPUTS_DIR / dist_part / sfc_seg / scale_part / n_part / gpu_seg
    return OUTPUTS_DIR / name / sfc_seg / gpu_seg


# Plan all configs (names + metadata) without generating any particle data
def _plan(generators, n_particles, scale_factors, rotations, out_of_bounds, dtype):
    if rotations is None:
        rotations = [(0, 0, 0)]
    has_nontrivial_rot = any(any(r != 0 for r in rot) for rot in rotations)
    configs = []
    for gen in generators:
        dname = _dist_name(gen)
        for scale in scale_factors:
            scale_str = _format_scale(scale)
            for rot in rotations:
                is_rotated = any(r != 0 for r in rot)
                rot_tag = ""
                if has_nontrivial_rot and is_rotated:
                    rot_tag = _format_rotation(rot)
                for n in n_particles:
                    n_str = _format_particle_count(n)
                    if rot_tag:
                        name = f"{dname}_{rot_tag}_{scale_str}_n{n_str}"
                    else:
                        name = f"{dname}_{scale_str}_n{n_str}"
                    configs.append({
                        "name": name, "gen": gen, "n": int(n),
                        "scale": scale, "rot": rot,
                        "is_rotated": is_rotated,
                        "out_of_bounds": out_of_bounds,
                        "dtype": dtype,
                    })
    return configs


# Generate one distribution and write it into an open h5 file
def _generate_one(f, cfg):
    name = cfg["name"]
    dtype = np.dtype(cfg["dtype"])
    print(f"  Generating {name} (dtype={dtype.name}) ...", end=" ", flush=True)
    x, y, z = cfg["gen"](cfg["n"], dtype=dtype)
    if cfg["is_rotated"]:
        R = _rotation_matrix(*cfg["rot"]).astype(dtype, copy=False)
        coords = R @ np.stack([x, y, z])
        x, y, z = coords[0], coords[1], coords[2]
        if cfg["out_of_bounds"] == "truncate":
            x, y, z = np.clip(x, -1, 1), np.clip(y, -1, 1), np.clip(z, -1, 1)
        elif cfg["out_of_bounds"] == "remove":
            mask = (np.abs(x) <= 1) & (np.abs(y) <= 1) & (np.abs(z) <= 1)
            x, y, z = x[mask], y[mask], z[mask]
        # np.clip / boolean-indexing may up-cast on some numpy versions; enforce dtype
        x = np.asarray(x, dtype=dtype)
        y = np.asarray(y, dtype=dtype)
        z = np.asarray(z, dtype=dtype)
    px, py, pz = perturb(len(x), cfg["scale"], dtype=dtype)
    g = f.create_group(name)
    g.create_dataset("ix", data=x, dtype=dtype)
    g.create_dataset("iy", data=y, dtype=dtype)
    g.create_dataset("iz", data=z, dtype=dtype)
    g.create_dataset("px", data=px, dtype=dtype)
    g.create_dataset("py", data=py, dtype=dtype)
    g.create_dataset("pz", data=pz, dtype=dtype)
    print("done", flush=True)


def _perf_data_path(name, rank):
    return Path(f"{name}.perf.rank{rank}.data")


# Run pca under nsys (default) or under perf record (flamegraph mode)
def _run_pca(name, nsys_output, num_gpus, launcher, np_flag, lets, flamegraph=False):
    bind_flag = ["--bind-to", "none"] if Path(launcher).name in ("mpirun", "mpiexec") else []
    lets_flag = ["--lets"] if lets else []
    pca_cmd = [str(PCA_BINARY), "--gpu", "--save", *lets_flag, str(PARTICLES_H5), name]

    if flamegraph:
        # Open MPI's %q{VAR} is only honored by a few flags (e.g. --output-filename),
        # not as general arg substitution. Use a per-rank shell that expands
        # $OMPI_COMM_WORLD_RANK itself, with a fallback to PMI_RANK for MPICH/Slurm.
        pca_quoted = " ".join(shlex.quote(x) for x in pca_cmd)
        shell_cmd = (
            f'RANK="${{OMPI_COMM_WORLD_RANK:-${{PMI_RANK:-0}}}}"; '
            f'exec perf record -F 99 --call-graph dwarf,8192 '
            f'-o {shlex.quote(name)}.perf.rank"$RANK".data '
            f'{pca_quoted}'
        )
        wrapper = ["bash", "-c", shell_cmd]
        cmd = [launcher, np_flag, str(num_gpus), *bind_flag, *wrapper]
    else:
        wrapper = [
            str(NSYS_BINARY), "profile",
            "-o", str(nsys_output),
            "--trace=cuda,nvtx",
            "--backtrace=fp",
            "--force-overwrite", "true",
        ]
        cmd = [launcher, np_flag, str(num_gpus), *bind_flag, *wrapper, *pca_cmd]

    print(f"  $ {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd)
    return result.returncode


# Move nsys-rep files into the output folder
def _collect_nsys_rep(nsys_output, output_folder):
    pattern = f"{nsys_output}*.nsys-rep"
    for rep in sorted(globmod.glob(pattern)):
        dest = output_folder / Path(rep).name
        print(f"  Moving {rep} -> {dest}", flush=True)
        shutil.move(rep, str(dest))


# Turn per-rank perf.data files into SVG flamegraphs in output_folder.
def _build_flamegraphs(name, num_gpus, output_folder, keep_perf_data=False):
    if not STACKCOLLAPSE_PL.exists() or not FLAMEGRAPH_PL.exists():
        print(f"  WARNING: FlameGraph scripts not found under {FLAMEGRAPH_DIR}")
        print(f"           Clone https://github.com/brendangregg/FlameGraph to {FLAMEGRAPH_DIR}")
        print(f"           Leaving raw perf.data files in place.")
        return
    if shutil.which("perf") is None:
        print("  WARNING: `perf` not on PATH; leaving raw perf.data files in place.")
        return

    for rank in range(num_gpus):
        perf_data = _perf_data_path(name, rank)
        if not perf_data.exists():
            print(f"  No {perf_data} found (rank {rank}), skipping flamegraph")
            continue

        script_path = perf_data.with_suffix(".script")
        folded_path = perf_data.with_suffix(".folded")
        svg_path = output_folder / f"flamegraph_{name}_rank{rank}.svg"
        folded_keep_path = output_folder / f"flamegraph_{name}_rank{rank}.folded"

        print(f"  Building {svg_path.name} ...", end=" ", flush=True)
        try:
            with script_path.open("w") as f, \
                 open(script_path.with_suffix(".err"), "w") as ferr:
                subprocess.run(["perf", "script", "-i", str(perf_data)],
                               stdout=f, stderr=ferr, check=True)
            with folded_path.open("w") as f:
                subprocess.run([str(STACKCOLLAPSE_PL), str(script_path)],
                               stdout=f, check=True)
            with svg_path.open("w") as f:
                subprocess.run([str(FLAMEGRAPH_PL),
                                "--title", f"{name} rank {rank}",
                                str(folded_path)],
                               stdout=f, check=True)
            shutil.move(str(folded_path), str(folded_keep_path))
            print("done", flush=True)
        except subprocess.CalledProcessError as e:
            print(f"FAILED (rc={e.returncode})", flush=True)
        finally:
            script_path.unlink(missing_ok=True)
            script_path.with_suffix(".err").unlink(missing_ok=True)
            folded_path.unlink(missing_ok=True)
            if not keep_perf_data:
                perf_data.unlink(missing_ok=True)


# Generate octree plots from any h5 files the pca binary wrote to outputs/
def _generate_plots(name, output_folder):
    pattern = str(OUTPUTS_DIR / f"domain_{name}_*rank*.h5")
    h5_files = sorted(globmod.glob(pattern))
    if not h5_files:
        print(f"  No octree h5 files found for {name}, skipping plots")
        return
    for h5_file in h5_files:
        h5_path = Path(h5_file)
        stem = h5_path.stem
        for tree in ("global",):
            png_name = f"{stem}_{tree}.png"
            png_path = output_folder / png_name
            cmd = [
                sys.executable, str(PLOT_SCRIPT),
                str(h5_path),
                "--tree", tree,
                "--leaves-only",
                "--slice-axis", "z", "--slice-pos", "0",
                "-o", str(png_path),
                "--title", f"{name} ({tree}) slice z=0",
            ]
            print(f"  Plotting {png_name} ...", end=" ", flush=True)
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                print("done", flush=True)
            else:
                print(f"FAILED (rc={r.returncode})", flush=True)
                if r.stderr:
                    print(f"    {r.stderr.strip()}")
        h5_path.unlink(missing_ok=True)
    leftover = sorted(globmod.glob(str(OUTPUTS_DIR / "domain_*.h5")))
    for f in leftover:
        Path(f).unlink(missing_ok=True)


# Lazily generate distributions in batches, profile, plot, clean up
def run_batches(generators, n_particles, scale_factors, rotations=None,
                out_of_bounds="truncate", batch_size=5, num_gpus=1, lets=False,
                dtype="float32", flamegraph=False, keep_perf_data=False):
    if not PCA_BINARY.exists():
        print(f"ERROR: {PCA_BINARY} not found. Build the project first.")
        sys.exit(1)
    if num_gpus < 1:
        print("ERROR: num_gpus must be >= 1")
        sys.exit(1)
    launcher, np_flag = _resolve_mpi_launcher()
    if not launcher:
        print("ERROR: mpirun/mpiexec not found on PATH.")
        print("       Load an Open MPI / HPC-X module before running, e.g.:")
        print("           module load nvhpc-hpcx-cuda12/25.3")
        print("       (srun fallback is disabled because Delta's HPC-X Open MPI is")
        print("        not built with SLURM PMI support and will abort in MPI_Init.)")
        sys.exit(1)

    dtype = np.dtype(dtype)
    sfc_kind, key_bits = _read_build_config()
    configs = _plan(generators, n_particles, scale_factors, rotations, out_of_bounds, dtype)
    total = len(configs)
    n_batches = (total + batch_size - 1) // batch_size
    print(f"Total configurations: {total}")
    print(f"Batch size: {batch_size}")
    print(f"Number of batches: {n_batches}")
    print(f"Particle dtype: {dtype.name}")
    print(f"MPI launcher: {launcher} {np_flag} {num_gpus}  (lets={'on' if lets else 'off'})")
    print(f"Build config (from CMakeCache.txt): SFC={sfc_kind}, key_bits={key_bits}")
    print(f"Output folder layout: {OUTPUTS_DIR}/<dist>/{sfc_kind}_{key_bits}/<scale>/<n>/{num_gpus}_gpus")
    print(f"Profiler: {'perf+flamegraph' if flamegraph else 'nsys'}")
    if flamegraph:
        if shutil.which("perf") is None:
            print("ERROR: flamegraph=True but `perf` is not on PATH.")
            sys.exit(1)
        if not STACKCOLLAPSE_PL.exists() or not FLAMEGRAPH_PL.exists():
            print(f"WARNING: FlameGraph scripts missing at {FLAMEGRAPH_DIR};")
            print(f"         clone https://github.com/brendangregg/FlameGraph there.")
            print(f"         Runs will still capture perf.data; SVGs will be skipped.")

    for batch_start in range(0, total, batch_size):
        batch = configs[batch_start : batch_start + batch_size]
        batch_num = batch_start // batch_size + 1

        print(f"\n{'='*70}")
        print(f"  BATCH {batch_num}/{n_batches}  ({len(batch)} distributions)")
        print(f"{'='*70}")

        print(f"\nWriting {len(batch)} distributions to {PARTICLES_H5} ...")
        with h5.File(str(PARTICLES_H5), "w") as f:
            for cfg in batch:
                _generate_one(f, cfg)

        for cfg in batch:
            name = cfg["name"]
            folder = _name_to_folder(name, num_gpus, sfc_kind, key_bits)
            folder.mkdir(parents=True, exist_ok=True)

            print(f"\n--- {name} ---")
            nsys_output = Path(name)
            rc = _run_pca(name, nsys_output, num_gpus, launcher, np_flag, lets,
                          flamegraph=flamegraph)
            if rc != 0:
                print(f"  WARNING: pca exited with code {rc}")
            _generate_plots(name, folder)
            if flamegraph:
                _build_flamegraphs(name, num_gpus, folder, keep_perf_data=keep_perf_data)
            else:
                _collect_nsys_rep(nsys_output, folder)

        print(f"\nCleaning up {PARTICLES_H5} ...")
        PARTICLES_H5.unlink(missing_ok=True)

    print(f"\n{'='*70}")
    print("All batches complete!")
    print(f"{'='*70}")
