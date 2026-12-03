enable f16;
// Whole image resampled bilinearly to size.xy in the top-left of a black 1024x1024 input.
struct Params { size:vec4<u32> }
@group(0) @binding(0) var source:texture_2d<f32>;
@group(0) @binding(1) var bilinear:sampler;
@group(0) @binding(2) var<storage,read_write> pixels:array<f16>;
@group(0) @binding(3) var<uniform> p:Params;
@compute @workgroup_size(16,16) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
  if(id.x>=1024u || id.y>=1024u){return;}
  var rgb=vec3<f32>(0.0);
  if(id.x<p.size.x && id.y<p.size.y){rgb=textureSampleLevel(source,bilinear,(vec2<f32>(id.xy)+0.5)/vec2<f32>(p.size.xy),0.0).rgb;}
  let i=id.y*1024u+id.x;
  for(var c=0u;c<3u;c++){pixels[c*1024u*1024u+i]=f16(rgb[c]);}
}
