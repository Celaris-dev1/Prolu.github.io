"""usage: bundle.py bundle.js web.glb bermuda.glb out.html"""
import sys, base64, os
j, a, b, o = sys.argv[1:5]; h = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'index.html')).read(); e = lambda f: base64.b64encode(open(f, 'rb').read()).decode()
h = h.replace('@@JS@@', open(j).read().replace('</script', '<\\/script')).replace('@@M1@@', e(a)).replace('@@M2@@', e(b)); open(o, 'w').write(h); print(o, len(h)//1024, 'KB')
