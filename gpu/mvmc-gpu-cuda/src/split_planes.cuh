// One CUDA block owns each walker. The two ranks exchange contiguous
// column-major [local planes, walkers] slices. Use the bounds selected
// by partition_range so odd plane counts need no padding or repacking.
__device__ inline size_t split_owned_slot(int q, int begin, int end) {
  return (size_t)begin * gridDim.x + (size_t)(end - begin) * blockIdx.x + (q - begin);
}

// Read in global projection order after the peer slice arrives.
__device__ inline size_t split_plane_slot(int q, int cut, int planes) {
  return q < cut ? split_owned_slot(q, 0, cut) : split_owned_slot(q, cut, planes);
}
