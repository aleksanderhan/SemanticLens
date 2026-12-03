enable f16;
// Language feature width; the search substitutes the encoder's value.
const DIMENSIONS=1152u;
struct Params { chunk:vec4<u32>, grid:vec4<u32> }
@group(0) @binding(0) var<storage,read> field:array<f16>;
@group(0) @binding(1) var<storage,read> query:array<f32>;
@group(0) @binding(2) var<storage,read> valid:array<u32>;
@group(0) @binding(3) var<storage,read_write> scores:array<vec2<f32>>;
@group(0) @binding(4) var<uniform> p:Params;
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
  let cell=g.x; var sum=0.0;
  for(var d=lane;d<DIMENSIONS;d+=128u){sum+=f32(field[cell*DIMENSIONS+d])*query[d];}
  sums[lane]=sum; workgroupBarrier();
  for(var s=64u;s>0u;s/=2u){if(lane<s){sums[lane]+=sums[lane+s];} workgroupBarrier();}
  if(lane==0u){let index=(p.chunk.y+cell/p.chunk.z)*p.grid.x+p.chunk.x+cell%p.chunk.z; scores[index]=vec2<f32>(clamp(sums[0],-1.0,1.0),f32(valid[cell]));}
}
