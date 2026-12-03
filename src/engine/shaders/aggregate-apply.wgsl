enable f16;
// Backbone feature width; the indexer substitutes the encoder's value.
const WIDTH=768u;
// Step 2: each row becomes the weighted mean of all cells' features.
struct Params { n:u32, row0:u32, rows:u32, pad:u32, mean:f32, scale:f32 }
@group(0) @binding(0) var<storage,read> weights:array<f32>;
@group(0) @binding(1) var<storage,read> features:array<f32>;
@group(0) @binding(2) var<storage,read_write> aggregated:array<f16>;
@group(0) @binding(3) var<uniform> p:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
  let d=id.x; let r=id.y; if(d>=WIDTH || r>=p.rows){return;}
  var sum=0.0; var total=0.0;
  for(var j=0u;j<p.n;j++){let w=weights[r*p.n+j]; total+=w; sum+=w*features[j*WIDTH+d];}
  aggregated[(p.row0+r)*WIDTH+d]=f16(sum/max(total,1e-12));
}
