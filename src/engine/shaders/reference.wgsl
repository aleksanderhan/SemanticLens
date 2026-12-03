enable f16;
// Language feature width; the search substitutes the encoder's value.
const DIMENSIONS=1152u;
struct Params { chunk:vec4<f32>, rect:vec4<f32>, image:vec4<f32> }
@group(0) @binding(0) var<storage,read> field:array<f16>;
@group(0) @binding(1) var<storage,read> valid:array<u32>;
@group(0) @binding(2) var<storage,read_write> query:array<f32>;
@group(0) @binding(3) var<uniform> p:Params;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
  let d=id.x; if(d>=DIMENSIONS){return;} var sum=0.0;
  for(var cell=0u;cell<u32(p.chunk.z*p.chunk.w);cell++){
    if(valid[cell]==0u){continue;}
    let lo=(p.chunk.xy+vec2<f32>(f32(cell%u32(p.chunk.z)),f32(cell/u32(p.chunk.z))))*16.0;
    let hi=min(lo+16.0,p.image.xy);
    let overlap=max(vec2<f32>(0.0),min(hi,p.rect.zw)-max(lo,p.rect.xy));
    sum+=overlap.x*overlap.y*f32(field[cell*DIMENSIONS+d]);
  }
  query[d]+=sum;
}
