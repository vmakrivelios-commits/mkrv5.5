"""Native publication charts and editable manuscript renderer.
All numerical plots come exclusively from registered RC5 native tables.
No invented plot values; no arbitrary local path or URL for image insertion.
"""
from __future__ import annotations
import io, re, zipfile
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap, BoundaryNorm
from docx import Document
from docx.shared import Inches, Pt

def figures(tables):
    r=tables['ITA PB round summary']; metrics=tables['ITA PB scenario and equity results']; sel=tables['ITA PB round decision matrix']
    output={}
    def new():
        f=Figure(figsize=(8,4.8),layout='constrained');FigureCanvasAgg(f);return f,f.subplots()
    def save(f,stem):
        for fmt in ('png','svg','pdf'):
            b=io.BytesIO();f.savefig(b,format=fmt,dpi=300,bbox_inches='tight');output['pb_'+stem+'.'+fmt]=b.getvalue()
    # Actual round classification.
    f,a=new();x=r['round'].to_numpy(); bottom=np.zeros(len(r))
    for k,color,label in [('green','#147D66','Green: all'),('grey','#AC7C23','Grey: mixed'),('red','#A33D45','Red: none')]:
        v=r[k].to_numpy();a.bar(x,v,bottom=bottom,color=color,label=label)
        for i,n in enumerate(v):
            if n>0:a.text(x[i],bottom[i]+n/2,str(int(n)),ha='center',va='center',fontsize=8,color='white',fontweight='bold')
        bottom+=v
    a.set(xlabel='Actual optimisation round',ylabel='Projects',xticks=x,title='Trichotomic classification by round');a.legend(ncols=3,loc='upper center',bbox_to_anchor=(.5,-.15));save(f,'rounds')
    # Round decision matrix, full rows, explicit 0/1 legend; ordered by first-round pattern only for visual readability.
    cols=list(sel.columns[1:]);m=sel[cols].to_numpy(dtype=int);order=np.argsort(m.sum(axis=1),kind='stable')
    f,a=new(); img=a.imshow(m[order],aspect='auto',interpolation='nearest',cmap=ListedColormap(['#e7e7e7','#176f62']),norm=BoundaryNorm([-.5,.5,1.5],2),rasterized=True)
    # Label round boundaries rather than overlapping dozens of scenario labels.
    groups=[str(k).split('_',1)[0] for k in cols];unique=list(dict.fromkeys(groups))
    positions=[np.mean([i for i,g in enumerate(groups) if g==k]) for k in unique]
    a.set(xticks=positions,xticklabels=[f'Round {k[1:]}' for k in unique],xlabel='Scenario selections within round',ylabel='Projects (sorted by number of selections for display)',title='Native binary decision matrix')
    for i in range(1,len(groups)):
        if groups[i]!=groups[i-1]:a.axvline(i-.5,color='black',linewidth=.7)
    cb=f.colorbar(img,ax=a,ticks=[0,1],shrink=.75);cb.ax.set_yticklabels(['Not selected','Selected']);save(f,'decision_matrix')
    # Draft price-of-fairness versus change in disadvantaged funding share.
    m0=metrics.loc[metrics['round']==1]
    if m0['delta_equity_index'].notna().any() and m0['price_of_fairness'].notna().any():
        f,a=new()
        for kind,g in m0.groupby('kind',sort=False):
            u=g.dropna(subset=['delta_equity_index','price_of_fairness'])
            if not u.empty:a.scatter(100*u['price_of_fairness'],100*u['delta_equity_index'],label=kind,s=30+90*u['lambda'],alpha=.8)
        a.axhline(0,color='#888888',linewidth=.7);a.axvline(0,color='#888888',linewidth=.7)
        a.set(xlabel='Price of fairness (% of reference nominal utility)',ylabel='Change in disadvantaged funding share (percentage points)',title='Feasible policy scenarios: value and equity');a.legend(title='Policy rule');save(f,'policy_tradeoff')
    # Round trajectory matrix and equal-weight policy stability, computed from the same registered evidence.
    projects=tables['ITA project selections and diagnostics']
    rcols=[c for c in projects if c.startswith('PB_round_') and c.endswith('_selection_frequency')]
    if rcols:
        v=projects[rcols].to_numpy(float).T;ix=np.argsort(v[0],kind='stable')
        f,a=new()
        im=a.imshow(v[:,ix],aspect='auto',interpolation='nearest',vmin=0,vmax=1,cmap='RdYlGn',rasterized=True)
        a.set(yticks=np.arange(len(rcols)),yticklabels=[f'Round {i+1}' for i in range(len(rcols))],xlabel='Projects (sorted by first-round frequency)',title='Round trajectories: representative selection frequencies')
        f.colorbar(im,ax=a,label='Share of feasible scenarios selecting project');save(f,'trajectories')
        f,a=new();a.hist(v[0],bins=np.linspace(0,1,11),color='#176f62',edgecolor='white')
        a.set(xlabel='Policy Stability Index (equal-weight selection frequency)',ylabel='Projects',title='Distribution across feasible initial scenarios');save(f,'policy_stability')
    cr=tables.get('ITA PB scenario call outcomes')
    if cr is not None and not cr.empty and cr['absorption'].notna().any():
        g=cr.pivot(index='scenario',columns='call',values='absorption')
        f=Figure(figsize=(max(8,len(g.columns)*.55),max(4.8,len(g)*.26)),layout='constrained');FigureCanvasAgg(f);a=f.subplots()
        im=a.imshow(100*g.to_numpy(float),aspect='auto',interpolation='nearest',vmin=0,vmax=100,cmap='YlGn',rasterized=True)
        a.set(yticks=np.arange(len(g)),yticklabels=g.index,xticks=np.arange(len(g.columns)),xticklabels=g.columns,title='Budget absorption by feasible policy and call')
        a.tick_params(axis='y',labelsize=7);a.tick_params(axis='x',labelrotation=45,labelsize=8);f.colorbar(im,ax=a,label='Allocated / available budget (%)');save(f,'absorption')
    # Actual scenario flow (counts, not fabricated conceptual process).
    count=len(r);f=Figure(figsize=(8,max(4.8,count*.85)),layout='constrained');FigureCanvasAgg(f);a=f.subplots();a.axis('off');ys=np.linspace(.92,.08,count)
    for i,row in enumerate(r.itertuples()):
        text=f'Round {row.round}: {row.feasible_scenarios} feasible settings\n{row.new_solves} solves; {row.fixed_before} prior fixed decisions'
        a.text(.5,ys[i],text,transform=a.transAxes,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round,pad=.5',fc='#edf5f2',ec='#176f62'))
        if i<count-1:a.annotate('',xy=(.5,ys[i+1]+.026),xytext=(.5,ys[i]-.026),xycoords=a.transAxes,arrowprops=dict(arrowstyle='->',color='#555555'))
    a.set_title('Actual round execution and prior fixations');save(f,'round_flow')
    # Allocation by call, paired actual native table.
    call=tables.get('ITA call allocations')
    if call is not None and {'S1','PB'}<=set(call['method']):
        g=call[call['method'].isin(['S1','PB'])].pivot(index='call',columns='method',values='cost_eur')/1e6
        f,a=new();y=np.arange(len(g));a.barh(y-.18,g['S1'],height=.34,label='MCDA-IP',color='#567599');a.barh(y+.18,g['PB'],height=.34,label='ITA-PB',color='#168477')
        a.set(yticks=y,yticklabels=g.index,xlabel='Selected requested expenditure (EUR million)',title='Matched call allocations');a.legend();save(f,'call_allocations')
    # Explicit stress results only when provided and successful.
    stress=tables.get('ITA PB explicit sensitivity')
    if stress is not None and 'changed_vs_final' in stress and stress['changed_vs_final'].notna().any():
        g=stress[stress['status']=='optimal'].dropna(subset=['changed_vs_final'])
        f,a=new();y=np.arange(len(g));a.barh(y,g['changed_vs_final'],color='#3f779e');a.set(yticks=y,yticklabels=g['stress_id'],xlabel='Projects with changed selection',title='Explicit sensitivity versus final policy');save(f,'sensitivity')
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for k,v in output.items():z.writestr(k,v)
    output['pb_figures.zip']=b.getvalue()
    return output

def manuscript_docx(markdown, images=None):
    """Render approved Markdown with editable Word tables and explicit native image links.
    Figure syntax: ![Approved caption](native:ITA_PB_pb_rounds.png)
    images is an allowlist of already hash-verified generated PNG bytes; no filesystem/network.
    """
    images=images or {};document=Document()
    style=document.styles['Normal'];style.font.name='Times New Roman';style.font.size=Pt(11)
    lines=markdown.splitlines();i=0
    def cells(line):return [v.strip().replace('**','') for v in line.strip().strip('|').split('|')]
    while i<len(lines):
        line=lines[i].strip()
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                row=cells(lines[i]); i+=1
                if row and all(re.fullmatch(r':?-{3,}:?',v) for v in row):continue
                rows.append(row)
            if rows:
                if not all(len(v)==len(rows[0]) for v in rows):raise ValueError('Malformed approved Markdown table')
                t=document.add_table(rows=0,cols=len(rows[0]));t.style='Table Grid'
                for j,row in enumerate(rows):
                    cs=t.add_row().cells
                    for k,v in enumerate(row):
                        run=cs[k].paragraphs[0].add_run(v);run.bold=j==0;run.font.size=Pt(9)
                # Repeated editable header row.
                from docx.oxml import OxmlElement
                t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
            continue
        match=re.fullmatch(r'!\[(.*?)\]\(native:([A-Za-z0-9_.-]+\.png)\)',line)
        if match:
            caption,name=match.groups()
            if name not in images:raise ValueError('Unregistered native figure in manuscript: '+name)
            document.add_picture(io.BytesIO(images[name]),width=Inches(6.1));document.add_paragraph(caption,style='Caption')
        elif line.startswith('!['):raise ValueError('Only approved native figure references allowed')
        elif line.startswith('# '):document.add_heading(line[2:],0)
        elif line.startswith('## '):document.add_heading(line[3:],1)
        elif line.startswith('### '):document.add_heading(line[4:],2)
        elif line:document.add_paragraph(line.replace('**',''))
        i+=1
    b=io.BytesIO();document.save(b);return b.getvalue()
