import fitz
from fastapi.testclient import TestClient
from app.main import app, extract_pdf, deterministic_extract, party_agent, department_agent, load_departments

def make_pdf(text):
 doc=fitz.open();page=doc.new_page();page.insert_text((50,50),text);data=doc.tobytes();doc.close();return data

def test_state_department_baseline():
 pdf=make_pdf("IN THE HIGH COURT OF JUDICATURE AT MADRAS\nW.P. No. 123 of 2026\n"
 "Petitioner A ... Petitioner\n-Vs-\n1. The State of Tamil Nadu, rep. by its Principal Secretary to Government, "
 "Housing and Urban Development Department, Fort St. George\nWRIT PETITION FILED UNDER ARTICLE 226\n"
 "The petitioner prays that the authority regularise the plot.")
 pages=extract_pdf(pdf);petition=deterministic_extract(pages)
 assert party_agent(petition).party=="State"
 assert department_agent(petition,load_departments()).department=="Housing and Urban Development"

def test_central_has_no_department():
 pdf=make_pdf("HIGH COURT\nPetitioner ... Petitioner\n-Vs-\n1. Union of India, rep. by Secretary, Ministry of Railways\nWRIT PETITION FILED UNDER ARTICLE 226\nPrayer: issue direction.")
 petition=deterministic_extract(extract_pdf(pdf))
 assert party_agent(petition).party=="Central"
 assert department_agent(petition,load_departments()).department is None

def test_invalid_pdf():
 try:extract_pdf(b"not pdf")
 except ValueError:assert True
 else:assert False

def test_api_rejects_non_pdf():
 client=TestClient(app)
 response=client.post("/api/classify",files={"file":("x.txt",b"hello","text/plain")})
 assert response.status_code==415
