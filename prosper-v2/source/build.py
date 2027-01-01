"""usage: build.py geodir outdir [bermuda.npz]  -> prosper_v2.blend + prosper_v2_full.glb (+ bermuda.glb)"""
import bpy, numpy as np, sys, os, math
from mathutils import Matrix, Vector
D = os.path.abspath(sys.argv[1]); OUT = os.path.abspath(sys.argv[2]); os.makedirs(OUT, exist_ok=True); G = np.load(D+'/geo.npz'); rng = np.random.default_rng(4)
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
def img(f, srgb): im = bpy.data.images.load(f'{D}/{f}'); im.colorspace_settings.name = 'sRGB' if srgb else 'Non-Color'; im.pack(); return im
fl_n = img('flesh_normal.jpg', False)
def mat(name, tex=None, vcol=False, nrm=None, nstr=1., rough=.55, spec=.22, sss=0., srad=(1., .22, .16), sscale=.06, emis=None, estr=0., base=(1, 1, 1)):
    M = bpy.data.materials.new(name); M.use_nodes = True; nt = M.node_tree; b = next(x for x in nt.nodes if x.type == 'BSDF_PRINCIPLED'); L = nt.links.new; I = b.inputs
    I['Base Color'].default_value = (*base, 1); I['Roughness'].default_value = rough; I['Specular IOR Level'].default_value = spec
    def T(im, sc_=None):
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = im
        if sc_: uv = nt.nodes.new('ShaderNodeUVMap'); uv.uv_map = 'UVMap'; mp = nt.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (sc_, sc_, 1); L(uv.outputs[0], mp.inputs[0]); L(mp.outputs[0], t.inputs[0])
        return t
    if tex: L(T(img(tex+'_albedo.jpg', True)).outputs['Color'], I['Base Color']); s = nt.nodes.new('ShaderNodeSeparateColor'); L(T(img(tex+'_rough.jpg', False)).outputs['Color'], s.inputs[0]); L(s.outputs['Green'], I['Roughness']); nrm = img(tex+'_normal.jpg', False)
    if vcol: a = nt.nodes.new('ShaderNodeVertexColor'); a.layer_name = 'Col'; L(a.outputs['Color'], I['Base Color'])
    if nrm: q = nt.nodes.new('ShaderNodeNormalMap'); q.inputs['Strength'].default_value = nstr; L(T(nrm).outputs['Color'], q.inputs['Color']); L(q.outputs['Normal'], I['Normal'])
    if sss: I['Subsurface Weight'].default_value = sss; I['Subsurface Radius'].default_value = srad; I['Subsurface Scale'].default_value = sscale
    if emis is not None: L(T(img(emis, True)).outputs['Color'], I['Emission Color']); I['Emission Strength'].default_value = estr
    return M
skin = dict(sss=.30, sscale=.07)
m_s = mat('Suckers', vcol=True, rough=.48, spec=.25, sss=.45, sscale=.03, nrm=fl_n, nstr=.5); m_h = mat('Hooks_chitin', vcol=True, rough=.30, spec=.45); m_w = mat('Membranes', vcol=True, rough=.5, sss=.55, sscale=.05)
MAT = dict(mantle=mat('Skin_mantle', 'mantle', **skin), fins=mat('Skin_fins', 'fins', sss=.5, sscale=.10), head=mat('Skin_head', 'head', **skin), arms=mat('Skin_arms', 'arms', **skin), decoy_arm=mat('Skin_decoy', 'decoy', emis='decoy_glow.jpg', estr=1.35, **skin),
  web=m_w, decoy_web=m_w, sucker=m_s, decoy_sucker=m_s, hook=m_h, decoy_hook=m_h, beak=mat('Beak_chitin', vcol=True, rough=.28, spec=.5), lips=mat('Flesh', vcol=True, rough=.45, sss=.5, sscale=.06, nrm=fl_n, nstr=.6),
  eye=mat('Eye', rough=.05, spec=.5, base=(1, 1, 1)), photophore=mat('Photophores', base=(.060, .030, .032), rough=.3, spec=.4, emis='glow_ramp.png', estr=3.6), decoy_photophore=mat('Photophores_decoy', base=(.035, .075, .095), rough=.2, spec=.5, emis='glow_ramp.png', estr=22.))
e = MAT['eye'].node_tree; t = e.nodes.new('ShaderNodeTexImage'); t.image = img('eye_albedo.jpg', True); e.links.new(t.outputs['Color'], next(x for x in e.nodes if x.type == 'BSDF_PRINCIPLED').inputs['Base Color'])
MAT['decoy_lips'] = MAT['lips']
# ---------- rig
names = [str(x) for x in G['bone_names']]; par, H, Tt = G['bone_parent'], G['bone_head'], G['bone_tail']; col = bpy.data.collections.new('Prosper V2'); sc.collection.children.link(col)
arm = bpy.data.armatures.new('Prosper_Rig'); rig = bpy.data.objects.new('Prosper_V2', arm); col.objects.link(rig); bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT')
for i, nme in enumerate(names):
    e = arm.edit_bones.new(nme); e.head, e.tail = H[i], Tt[i]; d = (e.tail-e.head).normalized(); e.align_roll(Vector((0, 0, 1)) if abs(d.z) < .95 else Vector((0, 1, 0)))
    if par[i] >= 0: e.parent = arm.edit_bones[names[par[i]]]
bpy.ops.object.mode_set(mode='OBJECT')
def make(name, V, F, uv=None, C=None, B=None, W=None, material=None, c=col):
    a = V[F]; ok = np.linalg.norm(np.cross(a[:, 2]-a[:, 0], a[:, 3]-a[:, 1]), axis=1) > 1e-9; F = F[ok]; me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(len(F)*4); me.loops.foreach_set('vertex_index', F.ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(len(F), dtype=np.int32)*4)
    if uv is not None: me.uv_layers.new(name='UVMap').data.foreach_set('uv', uv[ok].ravel())
    if C is not None: a = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[C, np.ones(len(C))].ravel().astype(np.float32)); me.color_attributes.active_color = a
    me.update(calc_edges=True); me.validate(); me.shade_smooth(); ob = bpy.data.objects.new(name, me); c.objects.link(ob); me.materials.append(material) if material else None
    if B is not None:
        for g in names: ob.vertex_groups.new(name=g)
        for g in np.unique(B):
            w = np.where(B == g, W, 0).sum(1); q_ = np.round(w*64).astype(int); grp = ob.vertex_groups[int(g)]
            for lv in np.unique(q_): lv > 0 and grp.add(np.nonzero(q_ == lv)[0].tolist(), int(lv)/64, 'REPLACE')
        ob.parent = rig; md = ob.modifiers.new('Rig', 'ARMATURE'); md.object = rig
    return ob
VC = {'web', 'sucker', 'hook', 'beak', 'lips', 'decoy_web', 'decoy_sucker', 'decoy_hook', 'decoy_lips'}
for k, m in MAT.items(): make(k.title(), G[k+'/V'], G[k+'/F'], G[k+'/UV'], G[k+'/C'] if k in VC else None, G[k+'/B'], G[k+'/W'], m)
# ---------- 10 s drift loop; frame 0 = sculpted pose
FR, STEP = 240, 12; sc.render.fps = 24; sc.frame_start, sc.frame_end = 0, FR
def rot(nme, t):
    w = 2*math.pi*t
    if nme == 'decoy_root' or not nme.startswith(('arm_', 'decoy_', 'fin_')): return 0., 0.
    a, j = nme.rsplit('_', 1); j = int(j)
    if a.startswith('fin'): return (1 if 'near' in a else -1)*math.radians(6)*(math.sin(2*w+j*.75)-math.sin(j*.75)), 0.
    p = sum(map(ord, a))*1.7; amp = math.radians(2.4 if a == 'decoy' else .45+.20*j); f = lambda w: (math.sin(w-j*.5+p), .7*math.sin(w-j*.45+p*2.3)); z, v = f(0), f(w); return amp*(v[0]-z[0]), amp*(v[1]-z[1])
rest = {n: arm.bones[n].matrix_local.to_3x3() for n in names}
for f in range(0, FR+1, STEP):
    t = f/FR
    for nme in names:
        pb = rig.pose.bones[nme]; pb.rotation_mode = 'QUATERNION'
        if nme == 'mantle': s = 1+.012*math.sin(4*math.pi*t); pb.scale = (s, 1, s); pb.keyframe_insert('scale', frame=f); continue
        if nme == 'decoy_root': pb.location = (0, .12*math.sin(2*math.pi*t), .08*(1-math.cos(2*math.pi*t))); pb.keyframe_insert('location', frame=f); continue
        if not nme.startswith(('arm', 'fin', 'decoy')): continue
        a, c_ = rot(nme, t); R0 = rest[nme]; q = Matrix.Rotation(a, 3, Vector((1, 0, 0)) if nme[0] == 'f' else Vector((0, 1, 0))) @ Matrix.Rotation(c_, 3, Vector((0, 0, 1))); pb.rotation_quaternion = (R0.inverted() @ q @ R0).to_quaternion(); pb.keyframe_insert('rotation_quaternion', frame=f)
rig.animation_data.action.name = 'Drift'; sc.frame_set(0)
def export(f, **k): bpy.ops.export_scene.gltf(filepath=f'{OUT}/{f}', export_format='GLB', use_selection=True, export_yup=True, **k)
if 'glb' in sys.argv:
    bpy.ops.object.select_all(action='DESELECT'); [o.select_set(True) for o in col.objects]; export('prosper_v2_full.glb', export_animations=True, export_frame_step=6, export_vertex_color='MATERIAL', export_image_format='AUTO')
if len(sys.argv) > 3 and sys.argv[3].endswith('.npz'):
    B = np.load(sys.argv[3]); bc = bpy.data.collections.new('Bermuda'); sc.collection.children.link(bc); be = make('Bermuda', B['V'], B['F'], C=B['C'], material=mat('Bermuda', vcol=True, rough=.55, spec=.25), c=bc)
    nt = be.data.materials[0].node_tree; bs = next(x for x in nt.nodes if x.type == 'BSDF_PRINCIPLED'); tc = nt.nodes.new('ShaderNodeTexCoord'); prev = None        # shark hide: denticle grain over slack wrinkles (renders only)
    for sc_, st, ds, rg in ((2.2, .32, .060, .6), (11., .30, .016, .65), (70., .35, .0030, .7)):
        n_ = nt.nodes.new('ShaderNodeTexNoise'); n_.inputs['Scale'].default_value = sc_; n_.inputs['Detail'].default_value = 5; n_.inputs['Roughness'].default_value = rg; bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = st; bp.inputs['Distance'].default_value = ds; nt.links.new(tc.outputs['Object'], n_.inputs['Vector']); nt.links.new(n_.outputs[0], bp.inputs['Height']); prev and nt.links.new(prev.outputs[0], bp.inputs['Normal']); prev = bp
    nt.links.new(prev.outputs[0], bs.inputs['Normal'])
    if 'glb' in sys.argv: bpy.ops.object.select_all(action='DESELECT'); be.select_set(True); export('bermuda.glb', export_animations=False, export_vertex_color='MATERIAL')
bpy.ops.wm.save_as_mainfile(filepath=f'{OUT}/prosper_v2.blend', compress=True); print({f: os.path.getsize(f'{OUT}/{f}')//1024 for f in os.listdir(OUT)})
