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
 with fitz.open(path) as doc:return "\n".join(page.get_text("text",sort=True) for page in doc)
def normalize(text):
 return re.sub(r"\b\d+\b"," <num> ",re.sub(r"\s+"," ",text.lower())).strip()
def features():
 return FeatureUnion([
  ("word",TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=100000,sublinear_tf=True)),
  ("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=2,max_features=100000,sublinear_tf=True)),
 ])
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--data-dir",type=Path,default=Path("data"));parser.add_argument("--output-dir",type=Path,default=Path("artifacts"));args=parser.parse_args()
 labels=pd.read_csv(args.data_dir/"labels.csv");rows=[]
 for row in labels.to_dict("records"):
  path=args.data_dir/"petitions"/row["file"]
  if not path.exists():continue
  try:text=pdf_text(path)
  except Exception:continue
  department=row.get("department")
  rows.append({**row,"department_canonical":ALIASES.get(department,department),"text":text})
 frame=pd.DataFrame(rows)
 if frame.empty:raise SystemExit("No labelled PDFs found. Copy labels.csv and petitions/ into data/.")
 frame["hash"]=frame.text.map(lambda text:hashlib.sha256(normalize(text).encode()).hexdigest())
 frame=frame.drop_duplicates("hash").reset_index(drop=True);args.output_dir.mkdir(parents=True,exist_ok=True)
 party_train,party_test=train_test_split(frame,test_size=.2,random_state=42,stratify=frame.party)
 party=Pipeline([("features",features()),("model",LogisticRegression(max_iter=2000,class_weight="balanced"))])
 party.fit(party_train.text,party_train.party);party_pred=party.predict(party_test.text);joblib.dump(party,args.output_dir/"party_model.joblib")
 canonical=set(pd.read_csv(args.data_dir/"departments.csv").department)
 state=frame[(frame.party=="State") & frame.department_canonical.notna()].copy()
 audit={"documents":len(frame),"party_counts":frame.party.value_counts().to_dict(),
        "state_missing_department":int((frame.party=="State").sum()-len(state)),
        "unmapped_departments":sorted(set(state.department_canonical)-canonical),
        "labelled_by_counts":frame.labelled_by.value_counts().to_dict(),
        "party_accuracy":accuracy_score(party_test.party,party_pred),
        "party_report":classification_report(party_test.party,party_pred,output_dict=True,zero_division=0)}
 # Rare classes (one labelled example) stay in training; they cannot be stratified into test.
 counts=state.department_canonical.value_counts()
 common=state[state.department_canonical.map(counts)>=2]
 rare=state[state.department_canonical.map(counts)<2]
 if common.department_canonical.nunique()>=2 and len(common)>=20:
  dtrain,dtest=train_test_split(common,test_size=.2,random_state=42,stratify=common.department_canonical)
  dtrain=pd.concat([dtrain,rare],ignore_index=True)
  dept=Pipeline([("features",features()),("model",LogisticRegression(max_iter=3000,class_weight="balanced"))])
  dept.fit(dtrain.text,dtrain.department_canonical);joblib.dump(dept,args.output_dir/"department_model.joblib")
  audit["department_accuracy"]=accuracy_score(dtest.department_canonical,dept.predict(dtest.text))
  audit["department_test_rows"]=len(dtest)
 else:
  audit["department_training_skipped"]="Not enough labelled examples across at least two departments."
 audit["rare_department_classes_kept_in_train"]=sorted(rare.department_canonical.unique().tolist())
 (args.output_dir/"label_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
 (args.output_dir/"metrics.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
 print(json.dumps(audit,indent=2))
if __name__=="__main__":main()
