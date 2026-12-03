enable f16;
struct Params { width:u32, height:u32, count:u32, pad:u32, origins:array<vec4<u32>,4> }
@group(0) @binding(0) var source:texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> pixels:array<f16>;
@group(0) @binding(2) var<uniform> p:Params;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
  let i=id.x; if (i>=p.count*512u*512u) {return;}
  let b=i/(512u*512u); let local=i%(512u*512u);
  let xy=vec2<u32>(local%512u,local/512u)+p.origins[b].xy;
  var rgb=vec3<f32>(0.0);
  if (xy.x<p.width && xy.y<p.height) {rgb=textureLoad(source,vec2<i32>(xy),0).rgb;}
  for (var c=0u;c<3u;c++) {pixels[(b*3u+c)*512u*512u+local]=f16(rgb[c]);}
}
