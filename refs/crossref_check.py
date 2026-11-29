import json, sys, time, urllib.request, urllib.parse
Q = [
 ("KahnWoltjer1959","Kahn Woltjer 1959 Intergalactic matter and the Galaxy Astrophysical Journal 130 705"),
 ("Slipher1913","Slipher 1913 radial velocity of the Andromeda Nebula Lowell Observatory Bulletin"),
 ("CoxLoeb2008","Cox Loeb 2008 The collision between the Milky Way and Andromeda MNRAS 386 461"),
 ("vdMG2008","van der Marel Guhathakurta 2008 M31 transverse velocity and Local Group mass from satellite kinematics ApJ 678 187"),
 ("Sohn2012","Sohn Anderson van der Marel 2012 The M31 velocity vector I Hubble Space Telescope proper motion measurements ApJ 753 7"),
 ("vdM2012a","van der Marel 2012 The M31 velocity vector II radial orbit toward the Milky Way and implied Local Group mass ApJ 753 8"),
 ("vdM2012b","van der Marel 2012 The M31 velocity vector III future Milky Way M31 M33 orbital evolution merging and fate of the Sun ApJ 753 9"),
 ("vdM2019","van der Marel 2019 First Gaia dynamics of the Andromeda system DR2 proper motions orbits and rotation of M31 and M33 ApJ 872 24"),
 ("Salomon2021","Salomon Ibata 2021 The proper motion of Andromeda from Gaia EDR3 confirming a nearly radial orbit MNRAS 507 2592"),
 ("Rusterucci2024","Rusterucci 2024 Reassessing the proper motions of M31/M33 with Gaia DR3 unravelling systematic uncertainties Astronomy Astrophysics 692 A30"),
 ("Wu2025","Wu 2025 proper motions of M31 and M33 Gaia five-parameter six-parameter Astronomy Astrophysics 701 A265"),
 ("Sawala2025","Sawala 2025 No certainty of a Milky Way-Andromeda collision Nature Astronomy"),
 ("Patel2017a","Patel Besla Sohn 2017 Orbits of massive satellite galaxies I a close look at the Large Magellanic Cloud and a new orbital history for M33 MNRAS 464 3825"),
 ("Patel2017b","Patel Besla Mandel 2017 Orbits of massive satellite galaxies II Bayesian estimates of the Milky Way and Andromeda masses MNRAS 468 3428"),
 ("Schiavi2020","Schiavi 2020 Future merger of the Milky Way with the Andromeda galaxy and the fate of their supermassive black holes Astronomy Astrophysics 642 A30"),
 ("Brunthaler2005","Brunthaler Reid Falcke 2005 The geometric distance and proper motion of the Triangulum galaxy M33 Science 307 1440"),
 ("Kallivayalil2013","Kallivayalil van der Marel Besla 2013 Third-epoch Magellanic Cloud proper motions I ApJ 764 161"),
 ("Besla2007","Besla Kallivayalil Hernquist 2007 Are the Magellanic Clouds on their first passage about the Milky Way ApJ 668 949"),
 ("Gomez2015","Gomez Besla 2015 And yet it moves the dangers of artificially fixing the Milky Way center of mass in the presence of a massive Large Magellanic Cloud ApJ 802 128"),
 ("Penarrubia2016","Penarrubia Gomez Besla Erkal Ma 2016 A timing constraint on the total mass of the Large Magellanic Cloud MNRAS 456 L54"),
 ("Erkal2019","Erkal 2019 The total mass of the Large Magellanic Cloud from its perturbation on the Orphan stream MNRAS 487 2685"),
 ("Cautun2019","Cautun Deason Frenk McAlpine 2019 The aftermath of the Great Collision between our Galaxy and the Large Magellanic Cloud MNRAS 483 2185"),
 ("LiWhite2008","Li White 2008 Masses for the Local Group and the Milky Way MNRAS 384 1459"),
 ("Chandrasekhar1943","Chandrasekhar 1943 Dynamical friction I general considerations ApJ 97 255"),
 ("NFW1997","Navarro Frenk White 1997 A universal density profile from hierarchical clustering ApJ 490 493"),
 ("ZB2003","Zentner Bullock 2003 Halo substructure and the power spectrum ApJ 598 49"),
 ("Li2021","Li Riess Busch Casertano Macri Yuan 2021 A sub-2 percent distance to M31 from photometrically homogeneous near-infrared Cepheid period-luminosity relations ApJ 920 84"),
 ("Ou2023","2023 distance to M33 AJ 165 137"),
 ("Pietrzynski2019","Pietrzynski 2019 A distance to the Large Magellanic Cloud that is precise to one per cent Nature 567 200"),
 ("McConnachie2012","McConnachie 2012 The observed properties of dwarf galaxies in and around the Local Group AJ 144 4"),
 ("GRAVITY2018","GRAVITY Collaboration 2018 Detection of the gravitational redshift in the orbit of the star S2 near the Galactic centre massive black hole A&A 615 L15"),
 ("ReidBrunthaler2004","Reid Brunthaler 2004 The proper motion of Sagittarius A* II the mass of Sagittarius A* ApJ 616 872"),
 ("DrimmelPoggio2018","Drimmel Poggio 2018 On the solar velocity Research Notes of the AAS 2 210"),
 ("Sobol2001","Sobol 2001 Global sensitivity indices for nonlinear mathematical models and their Monte Carlo estimates Mathematics and Computers in Simulation 55 271"),
 ("Saltelli2002","Saltelli 2002 Making best use of model evaluations to compute sensitivity indices Computer Physics Communications 145 280"),
 ("Saltelli2010","Saltelli Annoni Azzini Campolongo Ratto Tarantola 2010 Variance based sensitivity analysis of model output design and estimator for the total sensitivity index Computer Physics Communications 181 259"),
 ("Jansen1999","Jansen 1999 Analysis of variance designs for model output Computer Physics Communications 117 35"),
 ("Owen2014","Owen 2014 Sobol indices and Shapley value SIAM/ASA Journal on Uncertainty Quantification 2 245"),
 ("Song2016","Song Nelson Staum 2016 Shapley effects for global sensitivity analysis theory and computation SIAM/ASA Journal on Uncertainty Quantification 4 1060"),
 ("Gaia2016","Gaia Collaboration Prusti 2016 The Gaia mission Astronomy Astrophysics 595 A1"),
 ("GaiaDR3","Gaia Collaboration Vallenari 2023 Gaia Data Release 3 summary of the content and survey properties A&A 674 A1"),
 ("Lindegren2021","Lindegren 2021 Gaia Early Data Release 3 the astrometric solution A&A 649 A2"),
 ("Planck2020","Planck 2018 results VI cosmological parameters A&A 641 A6"),
 ("Astropy2022","Astropy Collaboration 2022 The Astropy Project sustaining and growing a community-oriented open-source project ApJ 935 167"),
 ("SciPy2020","Virtanen 2020 SciPy 1.0 fundamental algorithms for scientific computing in Python Nature Methods 17 261"),
 ("NumPy2020","Harris 2020 Array programming with NumPy Nature 585 357"),
 ("Watkins2019","Watkins van der Marel Sohn Evans 2019 Evidence for an intermediate-mass Milky Way from Gaia DR2 halo globular cluster motions ApJ 873 118"),
 ("Wang2020","Wang Han Cautun Li Ishigaki 2020 The mass of our Milky Way Science China Physics Mechanics Astronomy 63 109801"),
 ("Chamberlain2023","Chamberlain Price-Whelan Besla 2023 Implications of the Milky Way travel velocity for dynamical mass estimates of the Local Group ApJ 942 18"),
 ("Sawala2023","Sawala Teeriaho Johansson 2023 The timeless timing argument and the mass of the Local Group MNRAS"),
 ("Hunter2007","Hunter 2007 Matplotlib a 2D graphics environment Computing in Science Engineering 9 90"),
 ("Kroeker2011","Fardal 2013 Inferring the Andromeda Galaxy mass from its giant southern stream with Bayesian simulation sampling MNRAS 434 2779"),
 ("Raiffa","Kendall 1986 preposterior value of information"),
]
out = {}
for key, q in Q:
    url = "https://api.crossref.org/works?rows=3&query.bibliographic=" + urllib.parse.quote(q)
    req = urllib.request.Request(url, headers={"User-Agent": "refcheck-script/0.1"})
    try:
        items = json.load(urllib.request.urlopen(req, timeout=30))["message"]["items"]
    except Exception as e:
        print(key, "ERROR", e); continue
    res = []
    for it in items[:3]:
        au = it.get("author", [])
        res.append(dict(doi=it.get("DOI"), title=(it.get("title") or [""])[0][:150],
             authors="; ".join(f"{a.get('family','')} {a.get('given','')[:1]}" for a in au[:4]) + (" et al." if len(au)>4 else ""),
             nauth=len(au), journal=(it.get("container-title") or [""])[0], vol=it.get("volume"),
             page=it.get("page") or it.get("article-number"), year=(it.get("issued",{}).get("date-parts") or [[None]])[0][0]))
    out[key] = res
    r = res[0] if res else {}
    print(f"{key}: {r.get('authors')} | {r.get('year')} | {r.get('title')} | {r.get('journal')} {r.get('vol')} {r.get('page')} | {r.get('doi')}", flush=True)
    time.sleep(0.3)
json.dump(out, open("crossref_results.json","w"), indent=1)
