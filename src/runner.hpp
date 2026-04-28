#pragma once

#include "pcah5.hpp"
#include <highfive/H5File.hpp>
#include <cstdint>
#include <string>
#include <filesystem>

using Real = float;

#ifndef PCA_KEY_BITS
#define PCA_KEY_BITS 64
#endif

#if PCA_KEY_BITS == 32
using KeyType = std::uint32_t;
#elif PCA_KEY_BITS == 64
using KeyType = std::uint64_t;
#else
#error "PCA_KEY_BITS must be 32 or 64"
#endif

namespace fs = std::filesystem;

std::pair<double, double> runnerCpu(const std::vector<KeyType> &keys, const std::vector<Real> &ix,
               const std::vector<Real> &iy, const std::vector<Real> &iz,
               const std::vector<Real> &h, const std::vector<Real> &px,
               const std::vector<Real> &py, const std::vector<Real> &pz, int rank,
               int numRanks, int bucketSize, int bucketSizeFocus, float theta,
               std::string group_name, bool save);

std::pair<double, double> runnerGpu(const std::vector<KeyType> &keys, const std::vector<Real> &ix,
               const std::vector<Real> &iy, const std::vector<Real> &iz,
               const std::vector<Real> &h, const std::vector<Real> &px,
               const std::vector<Real> &py, const std::vector<Real> &pz, int rank,
               int numRanks, int bucketSize, int bucketSizeFocus, float theta,
               std::string group_name, bool save);

std::pair<double, double> runnerCpuMulti(const std::vector<KeyType> &keys, const std::vector<Real> &ix,
               const std::vector<Real> &iy, const std::vector<Real> &iz,
               const std::vector<Real> &h, const std::vector<Real> &px,
               const std::vector<Real> &py, const std::vector<Real> &pz, int rank,
               int numRanks, int bucketSize, int bucketSizeFocus, float theta,
               std::string group_name, bool save);

std::pair<double, double> runnerGpuMulti(const std::vector<KeyType> &keys, const std::vector<Real> &ix,
               const std::vector<Real> &iy, const std::vector<Real> &iz,
               const std::vector<Real> &h, const std::vector<Real> &px,
               const std::vector<Real> &py, const std::vector<Real> &pz, int rank,
               int numRanks, int bucketSize, int bucketSizeFocus, float theta,
               std::string group_name, bool save);

void runner(HighFive::File &file, std::string group_name, int rank,
            int numRanks, bool gpu, bool lets, int bucketSize, int bucketSizeFocus,
            float theta, bool save);
