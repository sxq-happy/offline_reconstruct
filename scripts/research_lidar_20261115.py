from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,json
from bs4 import BeautifulSoup
OUT=Path(__file__).resolve().parents[1]/'_commercial_compare_20261115/research'
OUT.mkdir(parents=True,exist_ok=True)
URLS={
 'search':'https://www.bing.com/search?q=MID360+offline+mapping+bundle+adjustment+BALM2+HBA+GLIM',
 'glim':'https://raw.githubusercontent.com/koide3/glim/master/README.md',
 'hba':'https://raw.githubusercontent.com/hku-mars/HBA/main/README.md',
 'balm2':'https://raw.githubusercontent.com/hku-mars/BALM/main/README.md',
 'voxelmap':'https://raw.githubusercontent.com/hku-mars/VoxelMap/master/README.md',
 'fasterlio':'https://raw.githubusercontent.com/gaoxiang12/faster-lio/main/README.md',
 'livox':'https://www.livoxtech.com/mid-360/specs',
 'r3live':'https://raw.githubusercontent.com/hku-mars/r3live/master/README.md',
 'gtsam_points':'https://raw.githubusercontent.com/koide3/gtsam_points/master/README.md'}
def fetch(kv):
 name,url=kv
 try:
  r=requests.get(url,timeout=18);r.raise_for_status();text=r.text
  if 'html' in r.headers.get('content-type',''):text=BeautifulSoup(text,'html.parser').get_text(' ',strip=True)
  (OUT/(name+'.txt')).write_text(text,encoding='utf-8');return {'name':name,'url':url,'ok':True,'excerpt':text[:600]}
 except Exception as e:return {'name':name,'url':url,'ok':False,'error':str(e)}
with ThreadPoolExecutor(max_workers=5) as pool:results=list(pool.map(fetch,URLS.items()))
(OUT/'sources.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
for r in results:print(json.dumps(r),flush=True)
