from enum import Enum

from pydantic import BaseModel


class DocumentType(str, Enum):
    PRESCRIPTION = "PRESCRIPTION"
    BLOOD_REPORT = "BLOOD_REPORT"
    ECG_REPORT = "ECG_REPORT"
    XRAY_REPORT = "XRAY_REPORT"
    SONOGRAPHY_REPORT = "SONOGRAPHY_REPORT"
    OTHER = "OTHER"


class PrescriptionData(BaseModel):
    doctor: str | None = None
    patient: str | None = None
    date: str | None = None
    medicines: list[str] | None = None
    dosage: list[str] | None = None
    frequency: list[str] | None = None
    duration: str | None = None
    instructions: str | None = None
    diagnosis: str | None = None


class BloodReportParameter(BaseModel):
    test: str | None = None
    value: str | None = None
    unit: str | None = None
    referenceRange: str | None = None
    abnormalFlag: str | None = None


class BloodReportData(BaseModel):
    patient: str | None = None
    date: str | None = None
    parameters: list[BloodReportParameter] | None = None


class EcgReportData(BaseModel):
    patient: str | None = None
    date: str | None = None
    heartRate: str | None = None
    rhythm: str | None = None
    intervals: str | None = None
    interpretation: str | None = None
    conclusion: str | None = None


class XrayReportData(BaseModel):
    patient: str | None = None
    date: str | None = None
    bodyPart: str | None = None
    findings: str | None = None
    impression: str | None = None


class SonographyReportData(BaseModel):
    patient: str | None = None
    date: str | None = None
    bodyPart: str | None = None
    findings: str | None = None
    impression: str | None = None


class OtherDocumentData(BaseModel):
    title: str | None = None
    date: str | None = None
    patient: str | None = None
    doctor: str | None = None
    summary: str | None = None
    entities: list[str] | None = None


EXTRACTION_SCHEMAS: dict[DocumentType, type[BaseModel]] = {
    DocumentType.PRESCRIPTION: PrescriptionData,
    DocumentType.BLOOD_REPORT: BloodReportData,
    DocumentType.ECG_REPORT: EcgReportData,
    DocumentType.XRAY_REPORT: XrayReportData,
    DocumentType.SONOGRAPHY_REPORT: SonographyReportData,
    DocumentType.OTHER: OtherDocumentData,
}
