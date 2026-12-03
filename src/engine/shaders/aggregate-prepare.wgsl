// Backbone feature width; the indexer substitutes the encoder's value.
const WIDTH=768u;
// Per cell: the weighted mean feature (in place) and its unit vector for self-correlation.
@group(0) @binding(0) var<storage,read_write> features:array<f32>;
@group(0) @binding(1) var<storage,read> weights:array<f32>;
@group(0) @binding(2) var<storage,read_write> unit:array<f32>;
@group(0) @binding(3) var<storage,read_write> valid:array<u32>;
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
  let cell=g.y*32768u+g.x; if(cell>=arrayLength(&weights)){return;}
  let weight=max(weights[cell],1e-12); var sum=0.0;
  for(var d=lane;d<WIDTH;d+=128u){let v=features[cell*WIDTH+d]/weight; features[cell*WIDTH+d]=v; sum+=v*v;}
  sums[lane]=sum; workgroupBarrier();
  for(var s=64u;s>0u;s/=2u){if(lane<s){sums[lane]+=sums[lane+s];} workgroupBarrier();}
  let norm=sqrt(sums[0]); let ok=weights[cell]>0.0 && norm>1e-12 && norm<3.4e38;
  for(var d=lane;d<WIDTH;d+=128u){unit[cell*WIDTH+d]=select(0.0,features[cell*WIDTH+d]/norm,ok);}
  if(lane==0u){valid[cell]=select(0u,1u,ok);}
}
