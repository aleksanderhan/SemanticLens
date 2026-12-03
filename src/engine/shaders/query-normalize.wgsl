// Language feature width; the search substitutes the encoder's value.
const DIMENSIONS=1152u;
@group(0) @binding(0) var<storage,read_write> query:array<f32>;
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128) fn main(@builtin(local_invocation_index) lane:u32) {
  var sum=0.0; for(var d=lane;d<DIMENSIONS;d+=128u){sum+=query[d]*query[d];}
  sums[lane]=sum; workgroupBarrier();
  for(var s=64u;s>0u;s/=2u){if(lane<s){sums[lane]+=sums[lane+s];} workgroupBarrier();}
  for(var d=lane;d<DIMENSIONS;d+=128u){query[d]/=max(sqrt(sums[0]),1e-12);}
  if(lane==0u){query[DIMENSIONS]=select(0.0,1.0,sums[0]>1e-24 && sums[0]<3.4e38);}
}
