import argparse, hashlib, json, re
from pathlib import Path
import fitz, joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

ALIASES={
 "Agriculture":"Agriculture and Farmers Welfare",
 "Industries":"Industries, Investment Promotion and Commerce",
 "Labour and Employment":"Labour Welfare and Skill Development",
 "Personnel and Administrative Reforms":"Human Resource Management",
 "Revenue":"Revenue and Disaster Management",
 "Social Welfare and Nutritious Meal Programme":"Social Welfare and Women Empowerment",
 "Backward Classes, Most Backward Classes and Minorities Welfare":"Backward Classes and Minorities Welfare",
}
def pdf_text(path):
 with fitz.open(path) as doc:return "\n".join(p.get_text("text",sort=True) for p in doc)
def norm(text):
 return re.sub(r"\b\d+\b"," <num> ",re.sub(r"\s+"," ",text.lower())).strip()
def features():
 return FeatureUnion([
  ("word",TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=100000,sublinear_tf=True)),
  ("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=2,max_features=100000,sublinear_tf=True)),
 ])
def main():
 p=argparse.ArgumentParser();p.add_argument("--data-dir",type=Path,default=Path("data"));p.add_argument("--output-dir",type=Path,default=Path("artifacts"));a=p.parse_args()
 labels=pd.read_csv(a.data_dir/"labels.csv");rows=[]
 for row in labels.to_dict("records"):
  path=a.data_dir/"petitions"/row["file"]
  if not path.exists():continue
  try:text=pdf_text(path)
  except Exception:continue
  department=row.get("department")
  rows.append({**row,"department_canonical":ALIASES.get(department,department),"text":text})
 frame=pd.DataFrame(rows)
 if frame.empty:raise SystemExit("No labelled PDFs found. Copy labels.csv and petitions/ into data/.")
 frame["hash"]=frame.text.map(lambda t:hashlib.sha256(norm(t).encode()).hexdigest())
 frame=frame.drop_duplicates("hash").reset_index(drop=True);a.output_dir.mkdir(parents=True,exist_ok=True)
 tr,te=train_test_split(frame,test_size=.2,random_state=42,stratify=frame.party)
 party=Pipeline([("features",features()),("model",LogisticRegression(max_iter=2000,class_weight="balanced"))])
 party.fit(tr.text,tr.party);pred=party.predict(te.text);joblib.dump(party,a.output_dir/"party_model.joblib")
 departments=set(pd.read_csv(a.data_dir/"departments.csv").department)
 state=frame[(frame.party=="State") & frame.department_canonical.notna()].copy()
 audit={"documents":len(frame),"party_counts":frame.party.value_counts().to_dict(),
        "state_missing_department":int((frame.party=="State").sum()-len(state)),
        "unmapped_departments":sorted(set(state.department_canonical)-departments),
        "labelled_by_counts":frame.labelled_by.value_counts().to_dict(),
        "party_accuracy":accuracy_score(te.party,pred),
        "party_report":classification_report(te.party,pred,output_dict=True,zero_division=0)}
 if state.department_canonical.nunique()>1 and len(state)>20:
  dtr,dte=train_test_split(state,test_size=.2,random_state=42,stratify=state.department_canonical)
  dept=Pipeline([("features",features()),("model",LogisticRegression(max_iter=3000,class_weight="balanced"))])
  dept.fit(dtr.text,dtr.department_canonical);joblib.dump(dept,a.output_dir/"department_model.joblib")
  audit["department_accuracy"]=accuracy_score(dte.department_canonical,dept.predict(dte.text))
 (a.output_dir/"label_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
 print(json.dumps(audit,indent=2))
if __name__=="__main__":main()
