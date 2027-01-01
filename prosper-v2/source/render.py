"""ROV-style lighting: lamps near the camera, falloff into black water.  usage: render.py blend geo.npz out.exr view width samples [frame 0-240]"""
import bpy, sys, numpy as np, math, json
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view as w2c
blend, geo, out, view, W, spp = sys.argv[1:7]; frame = int(sys.argv[7]) if len(sys.argv) > 7 else 0; W, spp = int(W), int(spp); bpy.ops.wm.open_mainfile(filepath=blend); G = np.load(geo); sc = bpy.context.scene; sc.frame_set(frame); g = lambda k: Vector(G[k].tolist())
def area(loc, tgt, size, power, color, gloss=True):
    d = bpy.data.lights.new('L', 'AREA'); d.shape = 'DISK'; d.size = size; d.energy = power; d.color = color; o = bpy.data.objects.new('L', d); o.location = loc; o.rotation_euler = (Vector(tgt)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); sc.collection.objects.link(o); o.visible_camera = False; o.visible_glossy = gloss
def spot(loc, tgt, power, color, deg, r=.25, gloss=True):
    d = bpy.data.lights.new('S', 'SPOT'); d.energy = power; d.color = color; d.spot_size = math.radians(deg); d.spot_blend = 1.; d.shadow_soft_size = r; o = bpy.data.objects.new('S', d); o.location = loc; o.rotation_euler = (Vector(tgt)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); sc.collection.objects.link(o); o.visible_camera = False; o.visible_glossy = gloss
LAMP, COOL = (1., .96, .90), (.50, .74, 1.)
REF = view.startswith(('ref_', 'bermuda', 'cmp_'))
if REF:                                                       # plain studio light for drawing reference
    for p, s_, w_ in (((-9, -16, 15), 9, 5200), ((14, -13, 7), 9, 2100), ((0, 15, 9), 14, 1800), ((0, -6, -16), 16, 1300), ((-22, 0, 3), 9, 1500)): area(p, (0, 0, 0), s_, w_, (1, 1, 1))
else:
    spot((-4.5, -12, 9.5), (-.5, 0, .2), 21000, LAMP, 92, .30); spot((6.5, -13, 6.0), (4.2, 0, 0), 5200, LAMP, 78, .45, False)          # two lamps, head brightest, tail falling away
    area((0, 5, 12), (0, 0, 0), 16, 620, COOL); area((-3, -8, -11), (0, 0, 0), 12, 260, COOL, False)                              # scattered light in the water
    spot((-7, 11, 4), (-3, 0, 0), 5200, COOL, 80, .8)                                                                            # lamp behind: bleeds through fins and webs
    for k, e, off in (('decoy_mid', 62, (0, -.7, .5)), ('decoy_mid', 50, (.3, .8, -.2)), ('stump', 0., (-.35, -.4, .1))):
        d = bpy.data.lights.new(k, 'POINT'); d.energy = e; d.color = (.16, .62, 1.); d.shadow_soft_size = .5; o = bpy.data.objects.new(k, d); o.location = g(k)+Vector(off); sc.collection.objects.link(o); o.visible_camera = False
# thin fins let light through
m = bpy.data.materials.get('Skin_fins'); nt = m.node_tree; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); o = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); tr = nt.nodes.new('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value = (.50, .075, .060, 1); mx = nt.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = .30; nt.links.new(b.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs[0])
w = bpy.data.worlds.new('Deep'); sc.world = w; w.use_nodes = True; bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (.010, .026, .045, 1); bg.inputs[1].default_value = .55
if REF: bg.inputs[0].default_value = (.55, .58, .62, 1); bg.inputs[1].default_value = .55
be = bpy.data.objects['Bermuda']; cam = bpy.data.cameras.new('Cam'); co = bpy.data.objects.new('Cam', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_end = 400; asp = 9/16; eye = g('eye_near'); fd = None
bk = g('beak'); ref = lambda p, t: (Vector(p), Vector(t))
if view == 'hero': loc, tgt, cam.lens = (-.5, -25, 2.2), (-.5, 0, -.45), 37; asp = 9/19; be.location = (-10.3, 2.6, .55); be.rotation_euler = (math.radians(-24), math.radians(4), math.radians(-17)); fd = 26; fs = 2.0; spot((-17, -9, 5), (-13, 3, .3), 4200, COOL, 70, .8)
elif view == 'scale': loc, tgt = (0, -60, 0), (0, 0, 0); cam.type = 'ORTHO'; cam.ortho_scale = 30; be.location = (8.2, 16, 3.3)
elif view == 'eye': loc, tgt, cam.lens = eye+Vector((-2.8, -6.0, 1.0)), eye+Vector((-.45, .3, -.15)), 50; fd = (Vector(loc)-eye).length-.35; fs = .30
elif view == 'arms': loc, tgt, cam.lens = bk+Vector((-7.2, -10.5, 1.7)), bk+Vector((-3.5, 0, -.1)), 38; fd = 10.0; fs = .6
elif view == 'quarter': loc, tgt, cam.lens = (13, -17, 8), (1.5, 0, -.2), 42
elif view == 'mantle': loc, tgt, cam.lens = (8.6, -9.5, 1.2), (5.6, 0, -.1), 42; fd = 9; fs = .6
elif view == 'decoy': loc, tgt, cam.lens = g('decoy_mid')+Vector((1.6, -7, .8)), g('decoy_mid')+Vector((-.1, 0, -.1)), 45; fd = 7; fs = .5
elif view == 'hooks': p = g('hooks_at'); loc, tgt, cam.lens = p+Vector((-1.1, -4.0, -.9)), p, 50; fd = 4.1; fs = .4
elif view == 'club': p = g('club'); loc, tgt, cam.lens = p+Vector((-.9, -3.6, .9)), p+Vector((.1, 0, 0)), 50; fd = 3.7; fs = .35
elif view == 'ref_side': loc, tgt = (0, -60, 0), (0, 0, 0); cam.type = 'ORTHO'; cam.ortho_scale = 21.5
elif view == 'ref_top': loc, tgt = (0, -.001, 60), (0, 0, 0); cam.type = 'ORTHO'; cam.ortho_scale = 21.5
elif view == 'ref_front': loc, tgt = (-60, 0, 0), (0, 0, 0); cam.type = 'ORTHO'; cam.ortho_scale = 15
elif view == 'bermuda': loc, tgt, cam.lens = (-1, -19, 2.0), (-7, 0, -.1), 42; be.location = (0, 0, 0)
elif view == 'cmp_side': loc, tgt = (0, -60, -2.9), (0, 0, -2.9); cam.type = 'ORTHO'; cam.ortho_scale = 22.5; asp = .66; be.location = (9.75, 0, -7.4)
elif view == 'cmp_top': loc, tgt = (0, -4.301, 60), (0, -4.3, 0); cam.type = 'ORTHO'; cam.ortho_scale = 22.5; asp = .74; be.location = (9.75, -8.9, 0)
elif view == 'faceoff': loc, tgt, cam.lens = (-7.2, -38, 3.0), (-7.2, 0, -.1), 36; asp = 9/22; be.location = (-10.6, 1.2, .5); be.rotation_euler = (math.radians(-14), math.radians(3), math.radians(-7)); fd = 38; fs = 2.0; spot((-20, -15, 9), (-17, 1, 0), 15000, LAMP, 80, .5); spot((-26, 9, 7), (-18, 1, 0), 5000, COOL, 80, .8)
if view not in ('scale', 'bermuda', 'faceoff', 'cmp_side', 'cmp_top'): be.hide_render = True
if REF:
    for ob in bpy.data.objects:
        if ob.type == 'MESH' and (ob.name.startswith('Decoy') if view != 'bermuda' else ob is not be): ob.hide_render = True
co.location = loc; co.rotation_euler = (Vector(tgt)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
if fd: cam.dof.use_dof = True; cam.dof.focus_distance = fd; cam.dof.aperture_fstop = fs
r = sc.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y, r.resolution_percentage = W, int(W*asp)//2*2, 100; c = sc.cycles; c.samples = spp; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.max_bounces = 5; c.diffuse_bounces = 3; c.glossy_bounces = 2; c.adaptive_threshold = .015; c.use_light_tree = True; c.sample_clamp_indirect = 4; c.caustics_reflective = c.caustics_refractive = False; r.film_transparent = True
vl = sc.view_layers[0]; vl.use_pass_z = True; vl.use_pass_emit = True; vl.use_pass_object_index = True; be.pass_index = 5; r.image_settings.media_type = 'MULTI_LAYER_IMAGE'; r.image_settings.file_format = 'OPEN_EXR_MULTILAYER'; r.image_settings.color_depth = '32'; r.filepath = out; bpy.context.view_layer.update()
P = lambda v: list(w2c(sc, co, Vector(v)))[:2]; json.dump(dict(l=P((-9.75, 0, 0)), r=P((9.75, 0, 0))), open(out+'.json', 'w')); bpy.ops.render.render(write_still=True)
