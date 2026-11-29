import json, urllib.request, time
DOIS = {"GRAVITY2018":"10.1051/0004-6361/201833718","Gaia2016":"10.1051/0004-6361/201629272",
"GaiaDR3":"10.1051/0004-6361/202243940","Lindegren2021":"10.1051/0004-6361/202039709",
"Planck2020":"10.1051/0004-6361/201833910","Astropy2022":"10.3847/1538-4357/ac7c74",
"SciPy2020":"10.1038/s41592-019-0686-2","NumPy2020":"10.1038/s41586-020-2649-2",
"Salomon2021":"10.1093/mnras/stab2253","Wu2025":"10.1051/0004-6361/202555477",
"Rusterucci2024":"10.1051/0004-6361/202452281","Sawala2025":"10.1038/s41550-025-02563-1",
"GaiaEDR3":"10.1051/0004-6361/202039657","VasilievBaumgardt2021":"10.1093/mnras/stab1475",
"Fardal2013":"10.1093/mnras/stt1121","Tamm2012":"10.1051/0004-6361/201220065"}
out={}
for k,d in DOIS.items():
    try:
        m=json.load(urllib.request.urlopen(urllib.request.Request("https://api.crossref.org/works/"+d,headers={"User-Agent":"refcheck-script/0.1"}),timeout=30))["message"]
        au=m.get("author",[])
        s=f"{k}: {'; '.join(a.get('family',a.get('name',''))+' '+a.get('given','')[:1] for a in au[:6])}{' et al.('+str(len(au))+')' if len(au)>6 else ''} | {(m.get('issued',{}).get('date-parts') or [[None]])[0][0]} | {(m.get('title') or [''])[0][:140]} | {(m.get('container-title') or [''])[0]} {m.get('volume')} {m.get('page') or m.get('article-number')} | {d}"
    except Exception as e:
        s=f"{k}: ERROR {e}"
    print(s, flush=True); out[k]=s; time.sleep(0.3)
json.dump(out,open("doi_results.json","w"),indent=1)
