struct Params { view:vec4<f32>, camera:vec4<f32>, image:vec4<f32>, overlay:vec4<f32>, selected:vec4<f32>, cell:vec4<f32> }
@group(0) @binding(0) var source:texture_2d<f32>;
@group(0) @binding(1) var imageSampler:sampler;
@group(0) @binding(2) var<storage,read> scores:array<vec2<f32>>;
@group(0) @binding(3) var<uniform> p:Params;
@group(0) @binding(4) var<storage,read> boxes:array<vec4<f32>>;
@vertex fn vertex(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {
  var v=array<vec2<f32>,3>(vec2<f32>(-1,-1),vec2<f32>(3,-1),vec2<f32>(-1,3)); return vec4<f32>(v[i],0,1);
}
fn readScore(x:i32,y:i32)->vec2<f32>{
  let gx=clamp(x,0,i32(p.image.z)-1); let gy=clamp(y,0,i32(p.image.w)-1);
  return scores[u32(gy)*u32(p.image.z)+u32(gx)];
}
// Scores are interpolated between cell centres; cells are `c` source pixels wide.
fn axisLookup(pos:f32,c:f32,count:f32)->vec2<f32>{
  let index=clamp(floor(pos/c-0.5),0.0,max(0.0,count-2.0));
  return vec2<f32>(index,clamp(pos/c-0.5-index,0.0,1.0));
}
fn boundary(s:vec2<f32>,box:vec4<f32>,line:f32)->bool{
  return all(s>=box.xy-vec2<f32>(line)) && all(s<=box.zw+vec2<f32>(line)) &&
    (abs(s.x-box.x)<line || abs(s.x-box.z)<line || abs(s.y-box.y)<line || abs(s.y-box.w)<line);
}
@fragment fn fragment(@builtin(position) coord:vec4<f32>)->@location(0) vec4<f32>{
  let s=(coord.xy-p.view.xy*0.5)/p.camera.z+p.camera.xy;
  if(any(s<vec2<f32>(0.0)) || any(s>=p.image.xy)){return vec4<f32>(0.055,0.067,0.075,1);}
  var color=textureSampleLevel(source,imageSampler,s/p.image.xy,0).rgb;
  if(p.camera.w>0.5){
    let ax=axisLookup(s.x,p.cell.x,p.image.z); let ay=axisLookup(s.y,p.cell.y,p.image.w);
    let a=readScore(i32(ax.x),i32(ay.x)); let b=readScore(i32(ax.x)+1,i32(ay.x));
    let c=readScore(i32(ax.x),i32(ay.x)+1); let d=readScore(i32(ax.x)+1,i32(ay.x)+1);
    let weight=vec4<f32>((1-ax.y)*(1-ay.y),ax.y*(1-ay.y),(1-ax.y)*ay.y,ax.y*ay.y)*vec4<f32>(a.y,b.y,c.y,d.y);
    let coverage=dot(weight,vec4<f32>(1));
    let score=dot(weight,vec4<f32>(a.x,b.x,c.x,d.x))/max(coverage,1e-12);
    let ok=coverage>0.0;
    if(p.overlay.z<0.5 && ok && score>=p.overlay.x){
      // Fixed ramp over [0,1]; violet to magenta to yellow stays visible on natural images.
      let t=clamp(score,0.0,1.0);
      let ramp=mix(vec3<f32>(0.42,0.20,0.95),vec3<f32>(1.0,0.16,0.56),smoothstep(0.0,0.5,t));
      color=mix(color,mix(ramp,vec3<f32>(1.0,0.90,0.20),smoothstep(0.5,1.0,t)),p.overlay.y);
    }
    if(p.overlay.z>0.5 && p.overlay.z<1.5 && ok && score<p.overlay.x){color*=1.0-p.overlay.y*0.94;}
    if(p.overlay.z>1.5){
      for(var i=0u;i<u32(p.overlay.w);i++) {if(boundary(s,boxes[i],1.2/p.camera.z)){color=vec3<f32>(0.35,0.95,0.72);}}
    }
  }
  if(p.selected.z>p.selected.x && boundary(s,p.selected,1.5/p.camera.z)){color=vec3<f32>(1.0,0.83,0.40);}
  return vec4<f32>(color,1);
}
