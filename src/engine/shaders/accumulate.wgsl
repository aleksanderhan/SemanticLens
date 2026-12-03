enable f16;
// Backbone feature width; the indexer substitutes the encoder's value.
const WIDTH=768u;
// Adds one tile's backbone features to the image-wide sum, tapered where tiles overlap.
struct Params { grid:vec4<u32>, tile:vec4<u32>, neighbors:vec4<u32> }
@group(0) @binding(0) var<storage,read> patches:array<f16>;
@group(0) @binding(1) var<storage,read_write> accum:array<f32>;
@group(0) @binding(2) var<storage,read_write> weights:array<f32>;
@group(0) @binding(3) var<uniform> p:Params;
fn taper(k:u32,lead:u32,trail:u32)->f32 {
  var w=1.0;
  if (lead==1u && k<4u) {w*= (f32(k)+0.5)/4.0;}
  if (trail==1u && k>=28u) {w*= (31.5-f32(k))/4.0;}
  return w;
}
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
  let local=vec2<u32>(group.x%32u,group.x/32u); let g=local+p.tile.xy;
  if (g.x>=p.grid.x || g.y>=p.grid.y) {return;}
  let cell=g.y*p.grid.x+g.x; let base=(p.grid.z*1024u+group.x)*WIDTH;
  let w=taper(local.x,p.neighbors.x,p.neighbors.y)*taper(local.y,p.neighbors.z,p.neighbors.w);
  for(var d=lane;d<WIDTH;d+=128u){accum[cell*WIDTH+d]+=w*f32(patches[base+d]);}
  if(lane==0u){weights[cell]+=w;}
}
