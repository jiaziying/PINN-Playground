/* Every dot corresponds to an entry in an exported network layer. */
(() => {
  'use strict';

  const mounted = new WeakMap();
  const names = {tanh:'Tanh MLP', fourier:'Fourier-feature MLP', siren:'SIREN', gated:'Gated MLP', rbf:'Gaussian RBF'};
  const coords = ['t', 'x', 'y'];
  const width = 356;
  const format = value => value !== 0 && Math.abs(value) < .0005 ? value.toExponential(2) : value.toFixed(4);

  function layout(kind, net) {
    const groups = [];
    const byId = {};
    let height = 0;

    function add(id, title, count, y, cx=width/2, boxWidth=296, columns=16) {
      const labeled = id==='input' || id==='output';
      let units;
      if(kind==='gated' && !labeled && count>3) {
        units=[0,Math.floor((count-1)/2),count-1];
      } else if(id==='basis') {
        units=window.WaveRepresentationConnections.incoming(kind,net,'output',0).map(edge=>edge.unit);
      } else {
        units=Array.from({length:count},(_,i)=>i);
      }
      const cols = Math.min(units.length, columns);
      const maxPitch = units.length<count ? 34 : 14;
      const pitch = labeled ? 34 : Math.min(maxPitch, (boxWidth-14)/cols);
      const rows = Math.ceil(units.length/cols);
      const h = 40 + (rows-1)*pitch;
      const positions = units.map((_,i) => ({
        x:cx + (i%cols-(cols-1)/2)*pitch, y:y+27+Math.floor(i/cols)*pitch
      }));
      const group = {id,title,count,units,cx,y,boxWidth,h,cols,pitch,positions};
      groups.push(group);
      byId[id]=group;
      height=Math.max(height,y+h);
      return group;
    }
    add('input','Inputs',3,4,width/2,138);
    const flows = [];
    if(kind==='gated') {
      const n=net.u.bias.length, top=height+19;
      add('start','Start',n,top,57,101,6);
      add('u','Encoder U',n,top,width/2,101,6);
      add('v','Encoder V',n,top,299,101,6);
      flows.push(['input','u'],['input','start'],['input','v']);
      net.gates.forEach((_,i)=>{
        const gate='gate'+i,mix='mix'+i,y=height+19;
        add(gate,'Gate '+(i+1),n,y,82,138,8);
        add(mix,'Mix '+(i+1),n,y,255,138,8);
        flows.push([i===0?'start':'mix'+(i-1),gate],[gate,mix,'across'],['u',mix,'left'],['v',mix,'right']);
      });
      add('output','Height',1,height+19,width/2,100);
      flows.push(['mix'+(net.gates.length-1),'output']);
    } else {
      if(kind==='rbf') add('basis','Gaussian centers',net.centers.length,height+16,width/2,320,22);
      else {
        if(kind==='fourier') add('encode','Fourier inputs',net.layers[0].weights[0].length,height+16);
        net.layers.slice(0,-1).forEach((layer,i)=>{
          const label=(kind==='siren'?'Sine ':'Tanh ')+(i+1);
          add('hidden'+i,label,layer.bias.length,height+16);
        });
      }
      add('output','Height',1,height+16,width/2,100);
      groups.slice(1).forEach((group,i)=>flows.push([groups[i].id,group.id]));
    }
    return {groups,byId,flows,height:height+5};
  }

  function label(group,i) {
    if(group.id==='input') return ['Time t','Position x','Position y'][i];
    if(group.id==='output') return 'Predicted wave height u';
    if(group.id==='basis') return 'Gaussian center '+(i+1);
    if(group.id.startsWith('mix')) return group.title+' · channel '+(i+1);
    return group.title+' · '+(group.id==='encode'?'feature ':'neuron ')+(i+1);
  }

  function markup(model, kind, side) {
    const {groups,byId,flows,height}=model;
    const marker='rn-direction-'+side;
    const boxes=groups.map(g=>'<rect class="rn-layer" x="'+(g.cx-g.boxWidth/2)+'" y="'+g.y+'" width="'+g.boxWidth+'" height="'+g.h+'" rx="7"/>').join('');
    const arrows=flows.map(([from,to,route])=>{
      const source=byId[from],target=byId[to];
      const y=source.y+source.h+1, end=target.y-2;
      let d='M'+source.cx+' '+y+' L'+target.cx+' '+end;
      if(route==='across') {
        const mid=source.y+source.h/2;
        d='M'+(source.cx+source.boxWidth/2)+' '+mid+' H'+(target.cx-target.boxWidth/2-2);
      } else if(route){
        const sign=route==='left'?-1:1;
        const lane=route==='left'?(to==='mix0'?173:164):(to==='mix0'?332:341);
        const middle=target.y+target.h/2+(route==='left'?-7:5);
        d='M'+source.cx+' '+y+' L'+lane+' '+(y+8)+' V'+middle+' H'+(target.cx+sign*(target.boxWidth/2+2));
      }
      return '<path class="rn-flow" d="'+d+'" marker-end="url(#'+marker+')"/>';
    }).join('');
    const dots=groups.map(g=>{
      const caption=g.title+(g.count>3 && g.units.length===g.count?' · '+g.count.toLocaleString('en-US'):'');
      let html='<text class="rn-title" text-anchor="middle" x="'+g.cx+'" y="'+(g.y+13)+'">'+caption+'</text>';
      g.positions.forEach(({x,y},slot)=>{
        const i=g.units[slot];
        const symbol=g.id==='input'?coords[i]:g.id==='output'?'u':'';
        const radius=symbol||g.id==='basis'?8:g.units.length<g.count?5.5:4.4;
        const hit=symbol?11:Math.min(g.pitch/2,11);
        const tab=g.id==='input'&&i===0?'0':'-1';
        html+='<g class="rn-node" role="button" tabindex="'+tab+'" aria-pressed="false" aria-label="'+label(g,i)+'" data-rnet-stage="'+g.id+'" data-rnet-unit="'+i+'">'
          +'<rect class="rn-target" x="'+(x-hit)+'" y="'+(y-hit)+'" width="'+(2*hit)+'" height="'+(2*hit)+'"/>'
          +'<circle class="rn-dot" cx="'+x+'" cy="'+y+'" r="'+radius+'"/>'
          +(g.id==='basis'?'<path class="rn-gaussian" transform="translate('+x+' '+y+')" d="M-6 2 C-3 2 -3 2 -2 -1 Q0 -7 2 -1 C3 2 3 2 6 2"/>':'')
          +(symbol?'<text class="rn-symbol" x="'+x+'" y="'+(y+3.2)+'" text-anchor="middle">'+symbol+'</text>':'')+'</g>';
      });
      return html;
    }).join('');
    return '<svg class="rn-graph" viewBox="0 0 '+width+' '+height+'" role="group" aria-label="'+names[kind]+', all layers. Use the arrow keys to explore neurons.">'
      +'<defs><marker id="'+marker+'" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="5" markerHeight="5" orient="auto"><path fill="#748d9f" d="M0 0L6 3L0 6Z"/></marker></defs>'
      +boxes+arrows+'<g class="rn-connections"></g>'+dots+'</svg>';
  }

  function showValue(state) {
    if(!state.selected) return;
    const {id,i}=state.selected;
    const group=state.model.byId[id];
    state.readLabel.textContent=label(group,i)+(['input','output'].includes(id)?'':' output');
    state.readValue.textContent=format(state.values[id][i]);
    state.reading.hidden=false;
  }

  function select(state,id,i,focus) {
    const {model,net,kind}=state;
    const group=model.byId[id],slot=group.units.indexOf(i),dst=group.positions[slot],node=state.nodes[id][slot];
    state.tabStop.setAttribute('tabindex','-1');
    state.tabStop.setAttribute('aria-pressed','false');
    node.setAttribute('aria-pressed','true');
    node.setAttribute('tabindex','0');
    state.tabStop=node;
    state.selected={id,i};
    state.sources.forEach(source=>source.classList.remove('rn-source'));
    state.sources=[];
    const visible=kind==='gated' ? (source,unit)=>model.byId[source].units.includes(unit) : undefined;
    const edges=window.WaveRepresentationConnections.incoming(kind,net,id,i,visible);
    state.links.innerHTML=edges.filter(edge=>edge.weight!==0).map(({stage,unit,weight})=>{
      const source=model.byId[stage],sourceSlot=source.units.indexOf(unit),src=source.positions[sourceSlot],sourceNode=state.nodes[stage][sourceSlot];
      state.sources.push(sourceNode);
      sourceNode.classList.add('rn-source');
      const middle=(src.y+dst.y)/2, size=Math.abs(weight);
      const thickness=1+3.4*size/(.5+size);
      return '<path class="rn-connection '+(weight<0?'negative':'positive')+'" stroke-width="'+thickness+'" d="M'+src.x+' '+src.y+' C'+src.x+' '+middle+' '+dst.x+' '+middle+' '+dst.x+' '+dst.y+'"><title>'+label(source,unit)+' → '+label(group,i)+' · weight '+format(weight)+'</title></path>';
    }).join('');
    showValue(state);
    if(focus) node.focus();
  }

  function create(host,kind,net,side) {
    const model=layout(kind,net);
    let caption='';
    if(kind==='gated') {
      const {units,count}=model.byId.u;
      caption='Each block shows the same '+units.length+' of '+count+' channels. Follow U and V into both mixing stages.';
    } else if(kind==='rbf') {
      const {units,count}=model.byId.basis;
      caption='The diagram shows the '+units.length+' centers with the largest absolute output weights. The prediction uses all '+count.toLocaleString('en-US')+' centers.';
    }
    host.innerHTML='<div class="rn-network"><div class="rn-readout-slot"><p class="rn-reading" aria-live="polite" hidden><span></span><output></output></p></div>'
      +(caption?'<p class="rn-caption">'+caption+'</p>':'')
      +'<div class="rn-view">'+markup(model,kind,side)+'</div></div>';
    const graph=host.querySelector('.rn-graph'),reading=host.querySelector('.rn-reading');
    const nodes={};
    for(const g of model.groups) nodes[g.id]=[];
    for(const node of graph.querySelectorAll('[data-rnet-stage]')) nodes[node.dataset.rnetStage].push(node);
    const state={net,kind,model,nodes,reading,tabStop:nodes.input[0],links:graph.querySelector('.rn-connections'),
      readLabel:reading.querySelector('span'),readValue:reading.querySelector('output'),sources:[],selected:null};
    graph.addEventListener('click',event=>{
      const node=event.target.closest('[data-rnet-stage]');
      if(node) select(state,node.dataset.rnetStage,Number(node.dataset.rnetUnit),false);
    });
    graph.addEventListener('keydown',event=>{
      const node=event.target.closest('[data-rnet-stage]');
      if(!node) return;
      const g=model.byId[node.dataset.rnetStage], row=model.groups.indexOf(g);
      let target=g, slot=g.units.indexOf(Number(node.dataset.rnetUnit));
      switch(event.key) {
        case 'Enter': case ' ': break;
        case 'Home': slot=0; break;
        case 'End': slot=g.units.length-1; break;
        case 'ArrowLeft': slot--; break;
        case 'ArrowRight': slot++; break;
        case 'ArrowUp': slot-=g.cols; break;
        case 'ArrowDown': slot+=g.cols; break;
        default: return;
      }
      if(slot<0 && row>0) {target=model.groups[row-1];slot=target.units.length-1;}
      else if(slot>=g.units.length && row<model.groups.length-1) {target=model.groups[row+1];slot=0;}
      slot=Math.min(target.units.length-1,Math.max(0,slot));
      event.preventDefault();
      select(state,target.id,target.units[slot],true);
    });
    return state;
  }

  function render(host,kind,net,point,side) {
    let state=mounted.get(host);
    if(!state||state.net!==net) {
      state=create(host,kind,net,side);
      mounted.set(host,state);
    }
    state.values=window.WaveRepresentationRuntime.layerOutputs(net,point);
    showValue(state);
  }
  window.WaveRepresentationNetwork=Object.freeze({render});
})();
