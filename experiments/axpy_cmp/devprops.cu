/* devprops.cu -- print the properties of device 0 that the occupancy
 * calculation and the paper's environment description need (D2, B10/B11).
 * Output: key,value lines. */
#include <cstdio>
#include <cuda_runtime.h>
int main (void)
{
  cudaDeviceProp p;
  if (cudaGetDeviceProperties (&p, 0) != cudaSuccess) { fprintf (stderr, "no device\n"); return 1; }
  size_t fr = 0, tot = 0; cudaMemGetInfo (&fr, &tot);
  size_t st = 0, hp = 0;
  cudaDeviceGetLimit (&st, cudaLimitStackSize);
  cudaDeviceGetLimit (&hp, cudaLimitMallocHeapSize);
  printf ("name,%s\n", p.name);
  printf ("compute_capability,%d.%d\n", p.major, p.minor);
  printf ("multiProcessorCount,%d\n", p.multiProcessorCount);
  printf ("maxThreadsPerMultiProcessor,%d\n", p.maxThreadsPerMultiProcessor);
  printf ("maxBlocksPerMultiProcessor,%d\n", p.maxBlocksPerMultiProcessor);
  printf ("regsPerMultiprocessor,%d\n", p.regsPerMultiprocessor);
  printf ("regsPerBlock,%d\n", p.regsPerBlock);
  printf ("maxThreadsPerBlock,%d\n", p.maxThreadsPerBlock);
  printf ("sharedMemPerMultiprocessor,%zu\n", p.sharedMemPerMultiprocessor);
  printf ("sharedMemPerBlock,%zu\n", p.sharedMemPerBlock);
  printf ("warpSize,%d\n", p.warpSize);
  printf ("l2CacheSize,%d\n", p.l2CacheSize);
  printf ("totalGlobalMem,%zu\n", p.totalGlobalMem);
  printf ("memGetInfo_total,%zu\n", tot);
  printf ("memGetInfo_free,%zu\n", fr);
  printf ("default_cudaLimitStackSize,%zu\n", st);
  printf ("default_cudaLimitMallocHeapSize,%zu\n", hp);
  printf ("unifiedAddressing,%d\n", p.unifiedAddressing);
  printf ("integrated,%d\n", p.integrated);
  return 0;
}
