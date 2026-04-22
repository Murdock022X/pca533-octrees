#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mpi.h>
#include <string>
#include <unistd.h>
#include <vector>

#include "pcah5.hpp"
#include "runner.hpp"

namespace fs = std::filesystem;

static int launcherExpectedSize() {
  for (const char *var : {"OMPI_COMM_WORLD_SIZE", "PMIX_SIZE", "PMI_SIZE",
                          "SLURM_NTASKS", "MV2_COMM_WORLD_SIZE"}) {
    if (const char *v = std::getenv(var)) {
      try {
        return std::stoi(v);
      } catch (...) {
      }
    }
  }
  return -1;
}

int main(int argc, char *argv[]) {
  auto printUsage = [&]() {
    std::cerr << "Usage: " << argv[0]
              << " [--gpu] [--theta <value>] [--bucket-size-global <value>] "
                 "[--bucket-size-focus <value>] <dataset filepath> <group "
                 "names ...>"
              << std::endl;
  };

  bool gpu = false;
  bool lets = false;
  bool save = false;
  double theta = 0.6;
  int bucketSize = 1024;
  int bucketSizeFocus = 64;

  int positionalStart = 1;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--help" || arg == "-h") {
      printUsage();
      return 0;
    }

    if (arg == "--gpu") {
      gpu = true;
    } else if (arg == "--lets") {
      lets = true;
    } else if (arg == "--save") {
      save = true;
    } else if (arg == "--theta") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --theta" << std::endl;
        printUsage();
        return 1;
      }
      try {
        theta = std::stod(argv[++i]);
      } catch (const std::exception &) {
        std::cerr << "Invalid value for --theta: " << argv[i] << std::endl;
        return 1;
      }
    } else if (arg == "--bucket-size") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --bucket-size-global" << std::endl;
        printUsage();
        return 1;
      }
      try {
        bucketSize = std::stoi(argv[++i]);
      } catch (const std::exception &) {
        std::cerr << "Invalid value for --bucket-size: " << argv[i]
                  << std::endl;
        return 1;
      }
    } else if (arg == "--bucket-size-focus") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --bucket-size-focus" << std::endl;
        printUsage();
        return 1;
      }
      try {
        bucketSizeFocus = std::stoi(argv[++i]);
      } catch (const std::exception &) {
        std::cerr << "Invalid value for --bucket-size-focus: " << argv[i]
                  << std::endl;
        return 1;
      }
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Unknown option: " << arg << std::endl;
      printUsage();
      return 1;
    } else {
      positionalStart = i;
      break;
    }
  }

  if (positionalStart >= argc || positionalStart + 1 >= argc) {
    printUsage();
    return 1;
  }

  MPI_Init(&argc, &argv);

  int rank = 0, numRanks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

  int expected = launcherExpectedSize();
  if (expected > 0 && expected != numRanks) {
    if (rank == 0) {
      std::cerr
          << "FATAL: MPI stack mismatch detected.\n"
          << "       Launcher expected " << expected
          << " processes but MPI_COMM_WORLD has size " << numRanks << ".\n"
          << "       This almost always means the binary was linked against a\n"
          << "       different MPI than the one mpirun/srun is from.\n"
          << "       Rebuild with the same module loaded that you launch with\n"
          << "       (e.g. `module load nvhpc-hpcx-cuda12/25.3` before cmake).\n";
    }
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  char host[256] = {0};
  gethostname(host, sizeof(host) - 1);

  int dev_count = 0;
  cudaError_t err = cudaGetDeviceCount(&dev_count);

  if (rank == 0) {
    std::cout << "MPI world size: " << numRanks
              << " (launcher expected: " << (expected > 0 ? std::to_string(expected) : std::string("unknown"))
              << ")" << std::endl;
  }
  std::cout << "Rank " << rank << "/" << numRanks << " on " << host
            << " sees " << dev_count << " GPUs" << std::endl;

  if (dev_count > 0) {
    cudaSetDevice(rank % dev_count);
    std::cout << "Rank " << rank << " setting device " << (rank % dev_count)
              << std::endl;
  }

  fs::path dataset_path(argv[positionalStart]);
  if (!fs::exists(dataset_path))
    throw std::runtime_error("Dataset file does not exist: " +
                             dataset_path.string());
  if (!fs::is_regular_file(dataset_path))
    throw std::runtime_error("Dataset path is not a regular file: " +
                             dataset_path.string());

  HighFive::File file(dataset_path.string(), HighFive::File::ReadOnly);

  for (int i = positionalStart + 1; i < argc; ++i) {
    std::string group_name(argv[i]);
    runner(file, group_name, rank, numRanks, gpu, lets, bucketSize,
           bucketSizeFocus, static_cast<float>(theta), save);
  }

  MPI_Finalize();

  return 0;
}
