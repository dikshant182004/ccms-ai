from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, TypedDict

import fitz
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
DEPARTMENTS_FILE = ROOT / "data" / "departments.csv"
Party = Literal["State", "Central", "Private"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    max_upload_bytes: int = 20 * 1024 * 1024
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    llm_enabled: bool = False
    llm_timeout_seconds: float = 45.0

    @property
    def use_llm(self) -> bool:
        return self.llm_enabled and bool(self.groq_api_key)


settings = Settings()


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=3000)
    page: int = Field(ge=1)
    section: str = "Unknown"


class Respondent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    designation: str | None = None
    organization: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)


class PetitionData(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_number: str | None = None
    petitioner_names: list[str] = Field(default_factory=list)
    respondents: list[Respondent] = Field(default_factory=list)
    relief_sought: str = ""
    subject_matter: list[str] = Field(default_factory=list)
    relevant_evidence: list[Evidence] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)


class PartyAgentResult(BaseModel):
    party: Party
    identified_entities: list[str] = Field(default_factory=list)
    entity_types: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    reasoning: str
    ambiguity_flags: list[str] = Field(default_factory=list)


class DepartmentAgentResult(BaseModel):
    department: str | None = None
    responsible_respondent: str | None = None
    subject_matter: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    reasoning: str
    ambiguity_flags: list[str] = Field(default_factory=list)


class ClassificationResponse(BaseModel):
    party: Party
    department: str | None = None
    confidence: float = Field(ge=0, le=1)
    needs_review: bool
    evidence: str
    reason: str | None = None


class PageText(BaseModel):
    page: int
    text: str


DEPARTMENT_ALIASES = {
    "Agriculture": "Agriculture and Farmers Welfare",
    "Industries": "Industries, Investment Promotion and Commerce",
    "Labour and Employment": "Labour Welfare and Skill Development",
    "Personnel and Administrative Reforms": "Human Resource Management",
    "Revenue": "Revenue and Disaster Management",
    "Social Welfare and Nutritious Meal Programme": "Social Welfare and Women Empowerment",
    "Backward Classes, Most Backward Classes and Minorities Welfare": "Backward Classes and Minorities Welfare",
}
STATE_PATTERNS = [
    r"government of tamil nadu", r"state of tamil nadu", r"tamil nadu state",
    r"secretary to government", r"district collector", r"municipal corporation",
    r"municipality", r"panchayat", r"state university", r"tamil nadu housing board",
    r"tamil nadu electricity", r"greater chennai corporation", r"local planning authority",
    r"chennai metropolitan development authority", r"tamil nadu public service commission",
    r"tamil nadu water supply and drainage board", r"twad board", r"state transport corporation",
    r"tangedco", r"tnpdcl", r"tneb", r"district social welfare officer",
    r"chief educational officer", r"government arts college", r"joint commissioner.{0,20}hr&ce",
    r"block development officer", r"district education officer",
]
CENTRAL_PATTERNS = [
    r"union of india", r"government of india", r"ministry of",
    r"central government", r"southern railway", r"railway board",
    r"national highways authority of india", r"bharat sanchar nigam",
    r"employees.? provident fund", r"provident fund organisation",
    r"life insurance corporation of india", r"state bank of india",
    r"central university", r"principal commissioner of income tax",
    r"income tax department", r"indian oil corporation", r"oil and natural gas corporation",
    r"central board of", r"department of posts", r"airport authority of india",
    r"food corporation of india",
]
PRIVATE_PATTERNS = [
    r"private limited", r"pvt\.? ltd", r"limited company", r"proprietor",
    r"correspondent, .*school", r"private college",
]


def load_departments() -> list[str]:
    with DEPARTMENTS_FILE.open(encoding="utf-8-sig", newline="") as handle:
        return [row["department"].strip() for row in csv.DictReader(handle)]


def extract_pdf(content: bytes) -> list[PageText]:
    if not content.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")
    try:
        doc = fitz.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise ValueError("The PDF could not be opened.") from exc
    if doc.needs_pass:
        doc.close()
        raise ValueError("Password-protected PDFs are not supported.")
    pages: list[PageText] = []
    try:
        if doc.page_count == 0:
            raise ValueError("The PDF contains no pages.")
        for index, page in enumerate(doc):
            text = page.get_text("text", sort=True)
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            pages.append(PageText(page=index + 1, text=text))
    finally:
        doc.close()
    if not any(len(page.text) >= 30 for page in pages):
        raise ValueError("No usable embedded text was found. Scanned PDFs need OCR; this prototype currently accepts text-based PDFs.")
    return pages


def _page_for(quote: str, pages: list[PageText]) -> int:
    needle = re.sub(r"\s+", " ", quote).strip().lower()[:80]
    for page in pages:
        hay = re.sub(r"\s+", " ", page.text).lower()
        if needle and needle in hay:
            return page.page
    return 1


def deterministic_extract(pages: list[PageText]) -> PetitionData:
    all_text = "\n".join(page.text for page in pages)
    case = re.search(r"\b(?:W\.?P\.?|Cont\.?P\.?|Crl\.?O\.?P\.?)\s*(?:\(MD\))?\s*No\.?\s*[^\n]{0,80}", all_text, re.I)

    # The cover page often abbreviates respondents; prefer the detailed respondent block
    # on the petition page rather than stopping at the first '-Vs-' occurrence.
    blocks: list[tuple[int, str]] = []
    for page in pages:
        if not re.search(r"-Vs\s*-", page.text, re.I):
            continue
        after = re.split(r"-Vs\s*-", page.text, maxsplit=1, flags=re.I)[-1]
        block = re.split(
            r"\n\s*(?:WRIT PETITION FILED|CONTEMPT PETITION FILED|CRIMINAL ORIGINAL PETITION|INDEX\b|AFFIDAVIT\b)",
            after, maxsplit=1, flags=re.I
        )[0].strip()
        if len(block) > 5:
            # Detailed blocks usually name the Secretary and department; score them higher.
            score = len(block) + (500 if re.search(r"department|rep\. by|secretary", block, re.I) else 0)
            blocks.append((score, block))
    block = max(blocks, default=(0, ""))[1]
    if not block:
        block = "\n".join(
            line for page in pages[:3] for line in page.text.splitlines()
            if re.search(r"respondent|secretary to government|union of india|government of tamil nadu", line, re.I)
        )

    lines = []
    for line in block.splitlines():
        line = line.strip(" .\t")
        if len(line) > 5 and not re.fullmatch(r"(?:\.\.\.)?\s*Respondents?", line, re.I):
            lines.append(line)
    block_text = " ".join(lines)[:2500]
    respondents = []
    for part in re.split(r"(?=\b\d+\.\s)", block_text):
        candidate = re.sub(r"^\d+\.\s*", "", part).strip()
        candidate = re.sub(r"\.\.\.\s*Respondents?.*$", "", candidate, flags=re.I).strip()
        if len(candidate) >= 6:
            respondents.append(Respondent(
                name=candidate[:500],
                designation="Secretary" if re.search(r"secretary", candidate, re.I) else None,
                evidence=[Evidence(text=candidate[:1000], page=_page_for(candidate, pages), section="Respondents")],
            ))

    relief = ""
    for page in pages:
        match = re.search(
            r"(?:petitioner prays that|prayer is that|it is therefore prayed that)(.{30,1200}?)(?:Dated at|Dated on|Counsel for|Solemnly affirmed)",
            page.text, re.I | re.S
        )
        if match:
            relief = re.sub(r"\s+", " ", match.group(1)).strip()
            break
    lower = all_text.lower()
    subjects = [term for term in [
        "pension", "treasury", "school", "teacher", "electricity", "land",
        "unapproved plot", "construction workers", "welfare board", "municipal",
        "road", "water supply", "admission", "promotion", "salary", "transfer certificate",
    ] if term in lower]
    evidence = []
    if block_text:
        evidence.append(Evidence(text=block_text[:1500], page=_page_for(block_text[:80], pages), section="Respondents"))
    if relief:
        evidence.append(Evidence(text=relief[:1200], page=_page_for(relief[:80], pages), section="Prayer / relief sought"))
    warnings = []
    if not respondents:
        warnings.append("Respondent block could not be confidently isolated.")
    if not relief:
        warnings.append("Prayer / relief section was not found.")
    return PetitionData(
        case_number=case.group(0).strip() if case else None,
        respondents=respondents, relief_sought=relief, subject_matter=subjects,
        relevant_evidence=evidence, extraction_warnings=warnings,
    )


@lru_cache
def get_llm():
    if not settings.llm_enabled:
        return None
    if not settings.groq_api_key:
        raise RuntimeError("LLM_ENABLED=true but GROQ_API_KEY is not configured.")
    # Groq exposes an OpenAI-compatible Chat Completions endpoint. We retain
    # ChatOpenAI as the client adapter, but authenticate against Groq.
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.groq_api_key,
        base_url=settings.groq_base_url,
        temperature=0,
        timeout=settings.llm_timeout_seconds,
        max_retries=2,
    )


def _ground_extraction(petition: PetitionData, pages: list[PageText]) -> PetitionData:
    """Discard model-generated evidence that cannot be verified against its cited page."""
    def supported(item: Evidence) -> bool:
        if item.page < 1 or item.page > len(pages):
            return False
        normalize = lambda value: re.sub(r"\s+", " ", value).strip().lower()
        return normalize(item.text) in normalize(pages[item.page - 1].text)

    warnings = list(petition.extraction_warnings)
    grounded_respondents = []
    for respondent in petition.respondents:
        valid = [item for item in respondent.evidence if supported(item)]
        if valid:
            grounded_respondents.append(respondent.model_copy(update={"evidence": valid}))
        else:
            warnings.append("A respondent extraction had no verifiable page quote and was excluded.")
    grounded_evidence = [item for item in petition.relevant_evidence if supported(item)]
    if petition.relevant_evidence and not grounded_evidence:
        warnings.append("Extracted evidence could not be verified against the source PDF.")
    return petition.model_copy(update={
        "respondents": grounded_respondents,
        "relevant_evidence": grounded_evidence,
        "extraction_warnings": list(dict.fromkeys(warnings)),
    })


def extraction_agent(pages: list[PageText]) -> PetitionData:
    llm = get_llm()
    if llm is None:
        return _ground_extraction(deterministic_extract(pages), pages)
    structured = llm.with_structured_output(PetitionData, method="json_schema", strict=False)
    page_text = "\n\n".join(f"[PAGE {page.page}]\n{page.text}" for page in pages)
    petition = structured.invoke(
        "Extract facts from this synthetic Madras High Court petition. Do not classify "
        "party or department. Extract respondents, petitioner names, case number, prayer "
        "and subject. Evidence must be verbatim and page numbers must match [PAGE N]. "
        "Do not infer missing facts; add extraction_warnings.\n\n" + page_text[:60000]
    )
    return _ground_extraction(petition, pages)


def party_agent(petition: PetitionData) -> PartyAgentResult:
    llm = get_llm()
    if llm is None:
        text = " ".join(respondent.name for respondent in petition.respondents).lower()
        state = [pattern for pattern in STATE_PATTERNS if re.search(pattern, text)]
        central = [pattern for pattern in CENTRAL_PATTERNS if re.search(pattern, text)]
        private = [pattern for pattern in PRIVATE_PATTERNS if re.search(pattern, text)]
        flags = []
        if state and central:
            party = "State"
            flags.append("Both State and Central indicators found; mixed respondents need review.")
        elif state:
            party = "State"
        elif central:
            party = "Central"
        elif private:
            party = "Private"
        else:
            party = "Private"
            flags.append("No reliable government entity indicator; provisional Private result.")
        evidence = [item for respondent in petition.respondents for item in respondent.evidence][:3]
        evidence = evidence or petition.relevant_evidence[:1]
        return PartyAgentResult(
            party=party, identified_entities=[r.name for r in petition.respondents],
            entity_types=state + central + private, evidence=evidence,
            reasoning="Deterministic respondent-entity baseline.", ambiguity_flags=flags,
        )
    structured = llm.with_structured_output(PartyAgentResult, method="json_schema", strict=False)
    return structured.invoke(
        "Classify who must answer: State, Central or Private. Base this on RESPONDENTS, "
        "not incidental mentions. State includes TN government officers, state boards, "
        "corporations, municipalities and state universities. Central includes Union "
        "ministries and central bodies. Private means private-only respondents. Mixed "
        "State/Central: provisionally choose State and flag review. Quote supplied evidence "
        "only; never invent quotes or page numbers.\n\n" + petition.model_dump_json()
    )


def department_agent(petition: PetitionData, departments: list[str]) -> DepartmentAgentResult:
    llm = get_llm()
    if llm is None:
        respondent_text = " ".join(respondent.name for respondent in petition.respondents)

        def find_matches(text: str) -> list[str]:
            found = []
            for alias, canonical in DEPARTMENT_ALIASES.items():
                if alias.lower() in text.lower():
                    found.append(canonical)
            for department in departments:
                if department.lower() in text.lower():
                    found.append(department)
            return list(dict.fromkeys(found))

        found = find_matches(respondent_text)
        source = "respondent"
        if not found:
            found = find_matches(petition.relief_sought + " " + " ".join(petition.subject_matter))
            source = "subject matter / prayer"
        department = found[0] if len(found) == 1 else None
        flags = []
        if len(found) > 1:
            flags.append("Multiple department references found; responsibility is ambiguous.")
        if not found:
            flags.append("No explicit department or verified alias found.")
        if source != "respondent" and department:
            flags.append("Department inferred from subject/prayer, not explicitly named in respondents.")
        evidence = petition.relevant_evidence[:2]
        evidence = evidence or [item for respondent in petition.respondents for item in respondent.evidence][:2]
        return DepartmentAgentResult(
            department=department,
            responsible_respondent=petition.respondents[0].name if petition.respondents else None,
            subject_matter=petition.subject_matter, evidence=evidence,
            reasoning=f"Deterministic {source} matching; verify the actual counter-affidavit authority.",
            ambiguity_flags=flags,
        )
    structured = llm.with_structured_output(DepartmentAgentResult, method="json_schema", strict=False)
    return structured.invoke(
        "Identify the ONE Tamil Nadu department responsible for filing the counter affidavit, "
        "not every department mentioned. Use respondent responsibility plus relief and subject. "
        "Choose only from this exact canonical list or null: " + " | ".join(departments) +
        ". For Central/Private or insufficient evidence return null. Multiple plausible "
        "departments must be flagged. Quote supplied evidence only.\n\n" + petition.model_dump_json()
    )


class GraphState(TypedDict, total=False):
    pages: list[PageText]
    departments: list[str]
    petition: PetitionData
    party_result: PartyAgentResult
    department_result: DepartmentAgentResult
    result: ClassificationResponse


def node_extract(state: GraphState) -> dict[str, Any]:
    return {"petition": extraction_agent(state["pages"])}


def node_party(state: GraphState) -> dict[str, Any]:
    return {"party_result": party_agent(state["petition"])}


def node_department(state: GraphState) -> dict[str, Any]:
    return {"department_result": department_agent(state["petition"], state["departments"])}


def node_aggregate(state: GraphState) -> dict[str, Any]:
    petition, party, dept = state["petition"], state["party_result"], state["department_result"]
    valid = set(state["departments"])
    selected_party = party.party
    selected_department = dept.department
    # Department-agent uncertainty is irrelevant for Central/Private cases.
    flags = list(party.ambiguity_flags) + list(petition.extraction_warnings)
    if selected_party == "State":
        flags.extend(dept.ambiguity_flags)
        if selected_department not in valid:
            selected_department = None
            flags.append("Department missing or outside canonical departments.csv list.")
    else:
        selected_department = None

    has_evidence = bool(party.evidence or petition.respondents)
    confidence = 0.35 + (0.25 if has_evidence else 0)
    confidence += 0.25 if selected_party == "State" and selected_department else (
        0.12 if selected_party != "State" and has_evidence else 0
    )
    confidence += 0.10 if petition.respondents and not petition.extraction_warnings else 0
    confidence += 0.05 if not flags else 0
    confidence = round(min(confidence, 0.95), 2)
    needs_review = bool(flags) or confidence < 0.75 or (selected_party == "State" and selected_department is None)

    evidence_items = petition.relevant_evidence or [
        item for respondent in petition.respondents for item in respondent.evidence
    ]
    evidence = " | ".join(
        f"[p.{item.page} · {item.section}] {item.text}" for item in evidence_items[:3]
    ) or "No reliable respondent evidence could be extracted."
    reason = party.reasoning + (" " + dept.reasoning if selected_party == "State" else "")
    if flags:
        reason += " Review: " + "; ".join(dict.fromkeys(flags))
    return {"result": ClassificationResponse(
        party=selected_party, department=selected_department, confidence=confidence,
        needs_review=needs_review, evidence=evidence[:5000], reason=reason[:1500],
    )}


@lru_cache
def get_graph():
    graph = StateGraph(GraphState)
    graph.add_node("extract", node_extract)
    graph.add_node("party_specialist", node_party)
    graph.add_node("department_specialist", node_department)
    graph.add_node("validate_aggregate", node_aggregate)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "party_specialist")
    graph.add_edge("extract", "department_specialist")
    graph.add_edge("party_specialist", "validate_aggregate")
    graph.add_edge("department_specialist", "validate_aggregate")
    graph.add_edge("validate_aggregate", END)
    return graph.compile()


async def run_classification(pages: list[PageText]) -> ClassificationResponse:
    output = await get_graph().ainvoke({"pages": pages, "departments": load_departments()})
    return output["result"]


app = FastAPI(title="CCMS AI", version="0.1.0", description="Evidence-backed court petition classification.")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "llm_enabled": settings.llm_enabled,
        "llm_configured": bool(settings.groq_api_key),
        "llm_provider": "groq" if settings.llm_enabled else None,
        "llm_model": settings.llm_model if settings.llm_enabled else None,
    }


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.post("/api/classify", response_model=ClassificationResponse)
async def classify(file: UploadFile = File(...)):
    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail="Upload a PDF file.")
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="PDF exceeds the 20 MB upload limit.")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return await run_classification(extract_pdf(content))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # Do not expose prompts, extracted PII or provider stack traces to clients.
        raise HTTPException(status_code=502, detail="Classification pipeline failed. Check server logs.") from exc
    finally:
        await file.close()
