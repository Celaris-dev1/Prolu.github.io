"""usage: bundle.py bundle.js web.glb out.html"""
import sys, base64, os
j, a, o = sys.argv[1:4]; h = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'index.html')).read()
h = h.replace('@@JS@@', open(j).read().replace('</script', '<\\/script')).replace('@@M1@@', base64.b64encode(open(a, 'rb').read()).decode()); open(o, 'w').write(h); print(o, len(h)//1024, 'KB')
