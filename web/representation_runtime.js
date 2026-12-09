/* Coordinates are [t,x,y]. Only diagonal Hessian entries are needed for the wave PDE. */
(() => {
  'use strict';
  const gridSize = 43;
  const nets = new WeakMap();
  const lastSlices = new WeakMap();
  const referenceCache = new Map();
  const denseRuntime = () => window.PINN_ARCH_RUNTIME;
  function stage(size) { return {v:new Float64Array(size), d:new Float64Array(6*size), z:new Float64Array(size)}; }
  function prepare(net) {
    if (nets.has(net)) return nets.get(net);
    const s={input:stage(3),output:stage(1)};
    if(net.kind==='gated') {
      const width=net.u.bias.length;
      s.u=stage(width); s.v=stage(width); s.initial=stage(width);
      s.gates=net.gates.map(()=>stage(width)); s.mix=net.gates.map(()=>stage(width));
    } else if(net.kind==='rbf') {
      s.rbf=stage(net.centers.length); s.invVar=net.widths.map(w=>1/(w*w));
    } else throw Error('Unsupported wave representation '+net.kind);
    s.input.d[0]=s.input.d[7]=s.input.d[14]=1;
    nets.set(net,s); return s;
  }
  function affine(input,block,output,tanh,deriv) {
    for(let i=0;i<output.v.length;i++) {
      const row=block.weights[i]; let z=block.bias[i];
      for(let j=0;j<row.length;j++) z+=row[j]*input.v[j];
      const value=tanh?Math.tanh(z):z; output.v[i]=value; output.z[i]=z;
      if(!deriv) continue;
      const off=6*i; output.d.fill(0,off,off+6);
      for(let j=0;j<row.length;j++) {
        const w=row[j],old=6*j;
        for(let k=0;k<6;k++) output.d[off+k]+=w*input.d[old+k];
      }
      if(tanh) {
        const slope=1-value*value, curvature=-2*value*slope;
        for(let k=0;k<3;k++) {
          const g=output.d[off+k]; output.d[off+k+3]=curvature*g*g+slope*output.d[off+k+3]; output.d[off+k]=slope*g;
        }
      }
    }
  }
  function runExtra(net,t,x,y,deriv) {
    const s=prepare(net); s.input.v.set([t,x,y]); let hidden;
    if(net.kind==='gated') {
      affine(s.input,net.u,s.u,true,deriv); affine(s.input,net.v,s.v,true,deriv); affine(s.input,net.h,s.initial,true,deriv);
      hidden=s.initial;
      for(let l=0;l<net.gates.length;l++) {
        const g=s.gates[l], h=s.mix[l]; affine(hidden,net.gates[l],g,true,deriv);
        for(let i=0;i<h.v.length;i++) {
          const delta=s.v.v[i]-s.u.v[i]; h.v[i]=s.u.v[i]+g.v[i]*delta;
          if(deriv) for(let axis=0;axis<3;axis++) {
            const j=6*i+axis, dd=s.v.d[j]-s.u.d[j];
            h.d[j]=s.u.d[j]+g.d[j]*delta+g.v[i]*dd;
            h.d[j+3]=s.u.d[j+3]+g.d[j+3]*delta+2*g.d[j]*dd+g.v[i]*(s.v.d[j+3]-s.u.d[j+3]);
          }
        }
        hidden=h;
      }
    } else {
      for(let i=0;i<net.centers.length;i++) {
        const c=net.centers[i],dt=t-c[0],dx=x-c[1],dy=y-c[2], iv=s.invVar[i];
        const phi=Math.exp(-.5*iv*(dt*dt+dx*dx+dy*dy)); s.rbf.v[i]=phi;
        if(deriv) for(let axis=0;axis<3;axis++) {
          const slope=-(s.input.v[axis]-c[axis])*iv, j=6*i+axis;
          s.rbf.d[j]=slope*phi; s.rbf.d[j+3]=(slope*slope-iv)*phi;
        }
      }
      hidden=s.rbf;
    }
    affine(hidden,net.out,s.output,false,deriv); return s;
  }
  function evaluate(net,t,x,y) {
    return net.kind==='mlp'?denseRuntime().evaluate(net,t,x,y):runExtra(net,t,x,y,false).output.v[0];
  }
  // Copy values from the forward pass before another point reuses the working arrays.
  function layerOutputs(net, {t,x,y}) {
    if(net.kind==='mlp') {
      const trace=denseRuntime().trace(net,t,x,y);
      const result={input:trace[0],output:trace[trace.length-1]};
      let i=1;
      if(net.inputEncoding.type==='fourier') result.encode=trace[i++];
      net.layers.slice(0,-1).forEach((_,layer)=>{result['hidden'+layer]=trace[i++];});
      return result;
    }
    const s=runExtra(net,t,x,y,false);
    const result={input:s.input.v.slice(),output:s.output.v.slice()};
    if(net.kind==='rbf') result.basis=s.rbf.v.slice();
    else {
      result.u=s.u.v.slice(); result.v=s.v.v.slice(); result.start=s.initial.v.slice();
      s.mix.forEach((layer,i)=>{
        result['gate'+i]=s.gates[i].v.slice();
        result['mix'+i]=layer.v.slice();
      });
    }
    return result;
  }
  function differentiate(net,t,x,y) {
    if(net.kind==='mlp') return denseRuntime().differentiate(net,t,x,y);
    const {output}=runExtra(net,t,x,y,true), [dt,dx,dy,dtt,dxx,dyy]=output.d;
    return {prediction:output.v[0],dt,dx,dy,dtt,dxx,dyy,residual:dtt-dxx-dyy};
  }
  const signed=(value,digits=3)=>Math.abs(value)<.5*10**(-digits)?(0).toFixed(digits):value.toFixed(digits);
  function mechanism(id,net,t,x,y,choice=null,level=0) {
    const z=[t,x,y];
    if(id==='rbf') {
      const s=runExtra(net,t,x,y,false);
      let strongest=0; const w=net.out.weights[0];
      for(let i=1;i<w.length;i++) if(Math.abs(w[i]*s.rbf.v[i])>Math.abs(w[strongest]*s.rbf.v[strongest])) strongest=i;
      const k=choice===null?strongest:Math.max(0,Math.min(w.length-1,choice));
      return {path:'coordinates → local Gaussian responses → weighted sum → height',index:k,center:net.centers[k],width:net.widths[k],weight:w[k],response:s.rbf.v[k],contribution:w[k]*s.rbf.v[k],strongest,detail:(choice===null?'Largest contribution by magnitude: center #':'Selected center #')+(k+1)+' at ('+net.centers[k].map(v=>signed(v,2)).join(', ')+'), width σ = '+signed(net.widths[k])+'. Its response φ = '+signed(s.rbf.v[k])+' times weight a = '+signed(w[k])+' contributes '+signed(w[k]*s.rbf.v[k])+'. All '+w.length+' contributions plus bias produce the prediction.'};
    }
    if(id==='gated') {
      const s=runExtra(net,t,x,y,false),j=Math.max(0,Math.min(s.u.v.length-1,choice??0)),l=Math.max(0,Math.min(s.gates.length-1,level));
      const u=s.u.v[j],v=s.v.v[j],g=s.gates[l].v[j],h=s.mix[l].v[j];
      return {index:j,u,v,g,h,path:'coordinates → encoders U and V → gated mixtures → height',detail:'Mixing stage '+(l+1)+', unit '+(j+1)+': U = '+signed(u)+', V = '+signed(v)+', G = '+signed(g)+'. The two terms (1 − G)U = '+signed((1-g)*u)+' and GV = '+signed(g*v)+' sum to '+signed(h)+'. G is a tanh value and may be negative.'};
    }
    const layer=net.layers[0], enc=net.inputEncoding; let input=z;
    if(id==='fourier') {
      const j=Math.max(0,Math.min(enc.matrix.length-1,choice??0)),b=enc.matrix[j],f=2*Math.PI*(b[0]*t+b[1]*x+b[2]*y);
      return {path:'coordinates → fixed frequency features → tanh layers → height',index:j,frequency:b,phase:f,sine:Math.sin(f),cosine:Math.cos(f),detail:'For fixed frequency vector #'+(j+1)+', b = ('+b.map(v=>signed(v,2)).join(', ')+'), the phase 2π b·z = '+signed(f)+'. Its input features are sin = '+signed(Math.sin(f))+' and cos = '+signed(Math.cos(f))+'.'};
    }
    const j=Math.max(0,Math.min(layer.bias.length-1,choice??0)),w=layer.weights[j], pre=layer.bias[j]+w.reduce((s,wi,j)=>s+wi*input[j],0);
    if(id==='siren') return {path:'coordinates → sine hidden layers → height',index:j,pre,detail:'First hidden layer, unit '+(j+1)+': weighted input = '+signed(pre)+', ω = '+signed(layer.omega,1)+', and sin(ω·input) = '+signed(Math.sin(layer.omega*pre))+'. Periodicity enters the hidden activations.'};
    return {path:'coordinates → tanh hidden layers → height',index:j,pre,detail:'First hidden layer, unit '+(j+1)+': weighted input = '+signed(pre)+'. Its tanh activation = '+signed(Math.tanh(pre))+'. The raw time and two spatial coordinates feed the first layer directly.'};
  }
  function exact(k,t,x,y) {
    let prediction=0,dtt=0,dxx=0,dyy=0;
    for(const [m,a] of [[1,.76],[k,.24]]) {
      const wn=Math.PI*Math.sqrt(m*m+1), value=a*Math.sin(m*Math.PI*x)*Math.sin(Math.PI*y)*Math.cos(wn*t);
      prediction+=value; dtt-=wn*wn*value; dxx-=m*m*Math.PI*Math.PI*value; dyy-=Math.PI*Math.PI*value;
    }
    return {prediction,dtt,dxx,dyy,residual:0};
  }
  function reference(k,t) {
    const cached=referenceCache.get(k); if(cached&&cached.t===t) return cached;
    const values=new Float64Array(gridSize*gridSize); let norm2=0;
    const ts=[1,k].map(m=>Math.cos(Math.PI*Math.sqrt(m*m+1)*t));
    for(let j=0;j<gridSize;j++) for(let i=0;i<gridSize;i++) {
      const x=i/(gridSize-1), y=j/(gridSize-1), v=Math.sin(Math.PI*y)*(.76*Math.sin(Math.PI*x)*ts[0]+.24*Math.sin(k*Math.PI*x)*ts[1]);
      values[j*gridSize+i]=v; norm2+=v*v;
    }
    const result={t,values,norm2}; referenceCache.set(k,result);return result;
  }
  function slice(net,k,t) {
    const cached=lastSlices.get(net); if(cached&&cached.t===t&&cached.k===k) return cached;
    const ref=reference(k,t), prediction=new Float32Array(ref.values.length), error=new Float32Array(prediction.length); let sq=0,r2=0;
    for(let j=0;j<gridSize;j++) for(let i=0;i<gridSize;i++) {
      const idx=j*gridSize+i, value=evaluate(net,t,i/(gridSize-1),j/(gridSize-1));
      const difference=value-ref.values[idx];prediction[idx]=value; error[idx]=Math.abs(difference);sq+=difference*difference;
    }
    for(let j=1;j<12;j+=2) for(let i=1;i<12;i+=2) r2+=differentiate(net,t,i/12,j/12).residual**2;
    const result={t,k,prediction,error,l2:Math.sqrt(sq/ref.norm2),rms:Math.sqrt(r2/36)};
    lastSlices.set(net,result);return result;
  }
  window.WaveRepresentationRuntime=Object.freeze({gridSize,evaluate,differentiate,layerOutputs,mechanism,exact,reference,slice});
})();
