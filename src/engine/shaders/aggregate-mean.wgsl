// Backbone feature width; the indexer substitutes the encoder's value.
const WIDTH=768u;
// Sum of all unit vectors; its squared length over n*n is the mean pairwise cosine.
struct Params { n:u32 }
@group(0) @binding(0) var<storage,read> unit:array<f32>;
@group(0) @binding(1) var<storage,read_write> total:array<f32>;
@group(0) @binding(2) var<uniform> p:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
  let d=id.x; if(d>=WIDTH){return;} var sum=0.0;
  for(var j=0u;j<p.n;j++){sum+=unit[j*WIDTH+d];}
  total[d]=sum;
}
