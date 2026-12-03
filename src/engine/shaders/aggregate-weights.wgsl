// Backbone feature width; the indexer substitutes the encoder's value.
const WIDTH=768u;
// RADSeg self-correlating global aggregation, step 1: for a block of rows i, the
// weight of every cell j is exp(scale*(cos(i,j)-mean)), or zero below the mean.
struct Params { n:u32, row0:u32, rows:u32, pad:u32, mean:f32, scale:f32 }
@group(0) @binding(0) var<storage,read> unit:array<f32>;
@group(0) @binding(1) var<storage,read_write> weights:array<f32>;
@group(0) @binding(2) var<uniform> p:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
  let j=id.x; let r=id.y; if(j>=p.n || r>=p.rows){return;}
  let a=(p.row0+r)*WIDTH; let b=j*WIDTH; var dot=0.0;
  for(var d=0u;d<WIDTH;d++){dot+=unit[a+d]*unit[b+d];}
  let c=(dot-p.mean)*p.scale;
  weights[r*p.n+j]=select(0.0,exp(c),c>=0.0);
}
