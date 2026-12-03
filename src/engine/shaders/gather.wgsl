enable f16;
// Backbone feature width; the indexer substitutes the encoder's value.
const WIDTH=768u;
// Copies up to 1024 cells of one field chunk, in chunk row order, into the language head's input.
struct Params { chunk:vec4<u32>, grid:vec4<u32> }
@group(0) @binding(0) var<storage,read> aggregated:array<f16>;
@group(0) @binding(1) var<storage,read_write> rows:array<f16>;
@group(0) @binding(2) var<uniform> p:Params;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
  let local=p.grid.z+g.x;
  if(local>=p.chunk.z*p.chunk.w){for(var d=lane;d<WIDTH;d+=128u){rows[g.x*WIDTH+d]=f16(0.0);} return;}
  let cell=(p.chunk.y+local/p.chunk.z)*p.grid.x+p.chunk.x+local%p.chunk.z;
  for(var d=lane;d<WIDTH;d+=128u){rows[g.x*WIDTH+d]=aggregated[cell*WIDTH+d];}
}
