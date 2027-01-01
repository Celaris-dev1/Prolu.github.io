# Prosper V2 model source

Scripts that build a 19.5 m squid hybrid model, its textures, rig, renders and browser viewer. The built model, images and
viewer are not stored here.

Photos of real squid were studied for anatomy and colour. None of them are included or used as textures.

## Build

Needs Python with `bpy`, `numpy`, `scipy`, `Pillow` and `OpenEXR`. Run from `source/`:

    python bermuda.py berm.npz
    python geo.py build 1.0 4096
    python build.py build out berm.npz glb
    python render.py out/prosper_v2.blend build/geo.npz hero.exr hero 3200 56
    python comp.py hero.exr hero.png hero

Views: hero, eye, mantle, arms, hooks, club, decoy, quarter, ref_side, ref_top, ref_front. With `berm.npz`: scale, bermuda,
faceoff, cmp_side, cmp_top.
