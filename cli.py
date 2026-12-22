import argparse, shutil, json
import pandas as pd
from pathlib import Path
from src.schema import ROOT
from src.validation import validate_project
from src.modeling import train_all, train_three_class_random_forest, train_m2rf_motive_benchmark
from src.video_features import extract_statement_aus
from src.schema import load_config
from src.liwc_integration import export_statement_texts, import_liwc_csv
from src.project import ensure_project_structure

def init_project():
    ensure_project_structure()
    for d in ["data/templates", "data/raw_videos", "data/frames", "data/processed", "models", "results", "logs"]:
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    print(f"Project structure ready: {ROOT}")
    print(f"Working metadata: {ROOT / 'data' / 'metadata'}")

def main():
    p=argparse.ArgumentParser(description="M2RF primary research pipeline: Truth / Intentional Lie / Uncertain")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("init")
    v=sub.add_parser("validate"); v.add_argument("--statements",default=str(ROOT/"data/templates/statements.csv")); v.add_argument("--features",default=str(ROOT/"data/templates/features.csv"))
    x=sub.add_parser("extract-au"); x.add_argument("--statements",required=True); x.add_argument("--videos",required=True); x.add_argument("--output",default=str(ROOT/"data/processed/au_features.csv")); x.add_argument("--sample-interval",type=float,default=0.05,help="Frame sampling interval in seconds; 0.05 seconds approximates 20 samples per second.")
    m=sub.add_parser("merge-features"); m.add_argument("--au-features",required=True); m.add_argument("--liwc-features",required=True); m.add_argument("--output",default=str(ROOT/"data/processed/features.csv"))
    e=sub.add_parser("export-liwc-inputs", help="Export one unmodified transcript text file per statement for licensed LIWC analysis")
    e.add_argument("--statements",required=True); e.add_argument("--output-dir",default=str(ROOT/"data/processed/liwc_inputs"))
    li=sub.add_parser("import-liwc-export", help="Import a licensed LIWC CSV export into the statement-level feature schema")
    li.add_argument("--export",required=True); li.add_argument("--output",default=str(ROOT/"data/processed/liwc_features.csv"))
    li.add_argument("--key-map",default=None); li.add_argument("--record-column",default=None)
    li.add_argument("--column-map",default=None,help="JSON object mapping canonical category to exact LIWC export column, e.g. '{\"negemo\":\"%%Negemo\"}'")
    li.add_argument("--liwc-version",default="Not recorded"); li.add_argument("--dictionary",default="Not recorded"); li.add_argument("--analysis-settings",default="Not recorded")
    t=sub.add_parser("train"); t.add_argument("--statements",required=True); t.add_argument("--features",required=True)
    t3=sub.add_parser("train-three-class", help="Train the optional supporting evidence-status Truth/Falsehood/Indeterminate RF baseline (not primary M2RF)")
    t3.add_argument("--statements",required=True); t3.add_argument("--features",required=True); t3.add_argument("--min-speakers-per-class",type=int,default=3)
    tm=sub.add_parser("train-m2rf", help="Train motive-driven Truth/Lie/Uncertain M2RF and multiclass benchmark classifiers")
    tm.add_argument("--statements",default=str(ROOT/"data"/"metadata"/"statements.csv")); tm.add_argument("--features",default=str(ROOT/"data"/"processed"/"features.csv")); tm.add_argument("--min-groups-per-class",type=int,default=5)
    args=p.parse_args()
    if args.command=="init": init_project()
    elif args.command=="validate":
        r=validate_project(args.statements,args.features); print(json.dumps(r,indent=2)); raise SystemExit(1 if r["issues"] else 0)
    elif args.command=="extract-au":
        statements=pd.read_csv(args.statements); videos=pd.read_csv(args.videos)
        required={"video_id","local_video_path","rights_status","ethics_status"}
        if not required.issubset(videos.columns): raise SystemExit(f"Video manifest missing columns: {sorted(required-set(videos.columns))}")
        joined=statements.merge(videos,on="video_id",how="left",suffixes=("","_video"))
        rows=[]
        config=load_config()
        for _,row in joined.iterrows():
            if str(row.get("rights_status","")).lower() not in {"approved","permitted","licensed","public_domain"}: raise SystemExit(f"Source rights not cleared for video_id={row.get('video_id')}; AU extraction blocked.")
            if str(row.get("ethics_status","")).lower() not in {"approved","waived"}: raise SystemExit(f"Ethics status not approved/waived for video_id={row.get('video_id')}; AU extraction blocked.")
            reviewed=str(row.get("face_speaker_reviewed","")).strip().lower() in {"true","1","yes"}
            if not reviewed:
                au={name:float("nan") for name in config["au_features"]}
            else:
                video_path=Path(str(row.get("local_video_path","")))
                if not video_path.exists(): raise SystemExit(f"Video file not found: {video_path}")
                au=extract_statement_aus(video_path,float(row.statement_start_seconds),float(row.statement_end_seconds),args.sample_interval)
                minimum=float(config.get("minimum_face_valid_fraction",0.25))
                if float(au.get("valid_frame_fraction",0.0)) < minimum:
                    au={name:float("nan") for name in config["au_features"]}
                else:
                    au={name:au.get(name,float("nan")) for name in config["au_features"]}
            rows.append({"statement_id":row.statement_id,"speaker_id":row.speaker_id,**au})
        out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out,index=False); print(f"Wrote {len(rows)} statement AU summaries to {out}")
    elif args.command=="merge-features":
        cfg=load_config(); au=pd.read_csv(args.au_features); liwc=pd.read_csv(args.liwc_features)
        keys=["statement_id","speaker_id"]
        for name,df in [("AU",au),("LIWC",liwc)]:
            if not set(keys).issubset(df.columns): raise SystemExit(f"{name} feature file requires statement_id and speaker_id")
        missing=[c for c in cfg["liwc_features"] if c not in liwc.columns]
        if missing: raise SystemExit(f"LIWC export missing configured categories: {missing}")
        for name,df in [("AU",au),("LIWC",liwc)]:
            if df[keys].isna().any().any() or df[keys].duplicated().any(): raise SystemExit(f"{name} feature keys must be populated and unique.")
        au_keys=set(map(tuple,au[keys].astype(str).to_numpy().tolist()))
        liwc_keys=set(map(tuple,liwc[keys].astype(str).to_numpy().tolist()))
        if au_keys != liwc_keys:
            only_au=len(au_keys-liwc_keys); only_liwc=len(liwc_keys-au_keys)
            raise SystemExit(f"AU/LIWC statement coverage differs (AU-only={only_au}, LIWC-only={only_liwc}). Resolve the ID/key-map mismatch; rows are not silently discarded.")
        merged=au.merge(liwc[keys+cfg["liwc_features"]],on=keys,how="inner",validate="one_to_one")
        out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); merged.to_csv(out,index=False); print(f"Wrote {len(merged)} aligned multimodal feature rows to {out}")
    elif args.command=="export-liwc-inputs":
        key_path=export_statement_texts(args.statements,args.output_dir)
        print(f"Wrote statement text files and key map: {key_path}")
    elif args.command=="import-liwc-export":
        column_map=json.loads(args.column_map) if args.column_map else None
        provenance={"product_version":args.liwc_version,"dictionary":args.dictionary,"analysis_settings":args.analysis_settings}
        out,meta=import_liwc_csv(args.export,args.output,args.key_map,args.record_column,column_map,provenance)
        print(f"Imported statement-level LIWC features: {out}\nImport metadata: {meta}")
    elif args.command=="train": print(json.dumps(train_all(args.statements,args.features),indent=2))
    elif args.command=="train-three-class": print(json.dumps(train_three_class_random_forest(args.statements,args.features,args.min_speakers_per_class),indent=2))
    elif args.command=="train-m2rf": print(json.dumps(train_m2rf_motive_benchmark(args.statements,args.features,args.min_groups_per_class),indent=2))
if __name__=="__main__": main()
