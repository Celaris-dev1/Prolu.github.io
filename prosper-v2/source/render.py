"""ROV-style lighting: lamps near the camera, falloff into black water.  usage: render.py blend geo.npz out.exr view width samples"""
import bpy, sys, numpy as np, math, json
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view as w2c
blend, geo, out, view, W, spp = sys.argv[1:7]; W, spp = int(W), int(spp); bpy.ops.wm.open_mainfile(filepath=blend); G = np.load(geo); sc = bpy.context.scene; sc.frame_set(0); g = lambda k: Vector(G[k].tolist())
def area(loc, tgt, size, power, color, gloss=True):
    d = bpy.data.lights.new('L', 'AREA'); d.shape = 'DISK'; d.size = size; d.energy = power; d.color = color; o = bpy.data.objects.new('L', d); o.location = loc; o.rotation_euler = (Vector(tgt)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); sc.collection.objects.link(o); o.visible_camera = False; o.visible_glossy = gloss
def spot(loc, tgt, power, color, deg, r=.25, gloss=True):
    d = bpy.data.lights.new('S', 'SPOT'); d.energy = power; d.color = color; d.spot_size = math.radians(deg); d.spot_blend = 1.; d.shadow_soft_size = r; o = bpy.data.objects.new('S', d); o.location = loc; o.rotation_euler = (Vector(tgt)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); sc.collection.objects.link(o); o.visible_camera = False; o.visible_glossy = gloss
LAMP, COOL = (1., .96, .90), (.50, .74, 1.)
spot((-4.5, -12, 9.5), (-.5, 0, .2), 21000, LAMP, 92, .30); spot((6.5, -13, 6.0), (4.2, 0, 0), 5200, LAMP, 78, .45, False)          # two lamps, head brightest, tail falling away
area((0, 5, 12), (0, 0, 0), 16, 620, COOL); area((-3, -8, -11), (0, 0, 0), 12, 260, COOL, False)                              # scattered light in the water
spot((-7, 11, 4), (-3, 0, 0), 5200, COOL, 80, .8)                                                                            # lamp behind: bleeds through fins and webs
for k, e, off in (('decoy_mid', 75, (0, -.7, .5)), ('decoy_mid', 60, (.3, .8, -.2)), ('stump', 2.5, (-.35, -.4, .1))):
    d = bpy.data.lights.new(k, 'POINT'); d.energy = e; d.color = (.16, .62, 1.); d.shadow_soft_size = .5; o = bpy.data.objects.new(k, d); o.location = g(k)+Vector(off); sc.collection.objects.link(o); o.visible_camera = False
# thin fins let light through
m = bpy.data.materials.get('Skin_fins'); nt = m.node_tree; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); o = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); tr = nt.nodes.new('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value = (.50, .075, .060, 1); mx = nt.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = .30; nt.links.new(b.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs[0])
w = bpy.data.worlds.new('Deep'); sc.world = w; w.use_nodes = True; bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (.010, .026, .045, 1); bg.inputs[1].default_value = .55
be = bpy.data.objects['Bermuda']; cam = bpy.data.cameras.new('Cam'); co = bpy.data.objects.new('Cam', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_end = 400; asp = 9/16; eye = g('eye_near'); fd = None
if view == 'hero': loc, tgt, cam.lens = (-1.9, -27, 2.4), (-1.9, 0, -.35), 36; asp = 9/21; be.location = (-11.6, 3.2, -.9); be.rotation_euler = (0, math.radians(5), math.radians(-16)); fd = 26; fs = 2.0; spot((-15, -7, 3.5), (-14, 3, -1.5), 2600, COOL, 70, .8)
elif view == 'scale': loc, tgt = (-.4, -60, 0), (-.4, 0, 0); cam.type = 'ORTHO'; cam.ortho_scale = 44; be.location = (19, 16, 3.4)
elif view == 'eye': loc, tgt, cam.lens = eye+Vector((-3.0, -6.6, 1.0)), eye+Vector((-.5, .3, -.15)), 50; fd = (Vector(loc)-eye).length-.35; fs = .30
elif view == 'arms': loc, tgt, cam.lens = (-9.0, -11.5, 1.6), (-4.6, 0, -.3), 40; fd = 10.5; fs = .6
elif view == 'quarter': loc, tgt, cam.lens = (13, -17, 8), (1.5, 0, -.2), 42
elif view == 'decoy': loc, tgt, cam.lens = g('decoy_mid')+Vector((1.8, -8, .8)), g('decoy_mid')+Vector((-.1, 0, -.1)), 45; fd = 8; fs = .5
elif view == 'hooks': p = Vector((-3.6, -1.5, .5)); loc, tgt, cam.lens = p+Vector((-1.2, -4.6, -.6)), p, 50; fd = 4.7; fs = .4
if view not in ('hero', 'scale'): be.hide_render = True
co.location = loc; co.rotation_euler = (Vector(tgt)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
if fd: cam.dof.use_dof = True; cam.dof.focus_distance = fd; cam.dof.aperture_fstop = fs
r = sc.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y, r.resolution_percentage = W, int(W*asp)//2*2, 100; c = sc.cycles; c.samples = spp; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.max_bounces = 5; c.diffuse_bounces = 3; c.glossy_bounces = 2; c.adaptive_threshold = .015; c.use_light_tree = True; c.sample_clamp_indirect = 4; c.caustics_reflective = c.caustics_refractive = False; r.film_transparent = True
vl = sc.view_layers[0]; vl.use_pass_z = True; vl.use_pass_emit = True; vl.use_pass_object_index = True; be.pass_index = 5; r.image_settings.media_type = 'MULTI_LAYER_IMAGE'; r.image_settings.file_format = 'OPEN_EXR_MULTILAYER'; r.image_settings.color_depth = '32'; r.filepath = out; bpy.context.view_layer.update()
P = lambda v: list(w2c(sc, co, Vector(v)))[:2]; json.dump(dict(l=P((-9.75, 0, -5)), r=P((9.75, 0, -5))), open(out+'.json', 'w')); bpy.ops.render.render(write_still=True)
