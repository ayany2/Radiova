from ultralytics import YOLO
import numpy as np
import cv2
import json

GROQ_CLIENT = None  

SEG_MODEL_PATH = "best.pt"                                  
DET_MODEL_PATH = "dental_yolov8_best (1).pt"   
CONDITION_COLORS = {
    "caries":      (0, 0, 255),      
    "Root Canal":  (255, 0, 255),    
    "Prosthesis":  (255, 165, 0),   
    "impaction":   (0, 165, 255),    
    "restoration": (0, 255, 255),    
    "root stump":  (128, 0, 128),    
}
HEALTHY_COLOR = (0, 255, 0)          
UNASSIGNED_COLOR = (200, 200, 200)   


def load_models():
    seg_model = YOLO(SEG_MODEL_PATH)
    det_model = YOLO(DET_MODEL_PATH)
    return seg_model, det_model


def run_segmentation(seg_model, image_path, conf=0.25):
    """Returns list of {tooth_id, polygon (Nx2 np.array), conf}"""
    result = seg_model.predict(image_path, conf=conf, verbose=False)[0]
    teeth = []
    if result.masks is None:
        return teeth

    names = result.names 
    for i, poly in enumerate(result.masks.xy):        
        cls_idx = int(result.boxes.cls[i].item())
        conf_i = float(result.boxes.conf[i].item())
        teeth.append({
            "tooth_id": names[cls_idx],
            "polygon": poly,                          
            "conf": conf_i,
        })
    return teeth


def run_detection(det_model, image_path, conf=0.25):
    """Returns list of {label, bbox (x1,y1,x2,y2), conf}"""
    result = det_model.predict(image_path, conf=conf, verbose=False)[0]
    findings = []
    names = result.names
    for i in range(len(result.boxes)):
        cls_idx = int(result.boxes.cls[i].item())
        conf_i = float(result.boxes.conf[i].item())
        x1, y1, x2, y2 = result.boxes.xyxy[i].tolist()
        findings.append({
            "label": names[cls_idx],
            "bbox": (x1, y1, x2, y2),
            "conf": conf_i,
        })
    return findings


def bbox_overlap_fraction(bbox, polygon):
    x1, y1, x2, y2 = bbox
    box_poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    all_pts = np.vstack([polygon, box_poly])
    x_min, y_min = all_pts.min(axis=0).astype(int) - 2
    x_max, y_max = all_pts.max(axis=0).astype(int) + 2
    w, h = x_max - x_min, y_max - y_min
    if w <= 0 or h <= 0:
        return 0.0

    mask_tooth = np.zeros((h, w), dtype=np.uint8)
    mask_box = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask_tooth, [np.round(polygon - [x_min, y_min]).astype(np.int32)], 1)
    cv2.fillPoly(mask_box, [np.round(box_poly - [x_min, y_min]).astype(np.int32)], 1)

    inter = np.logical_and(mask_tooth, mask_box).sum()
    box_area = mask_box.sum()
    if box_area == 0:
        return 0.0
    return inter / box_area


def merge_case(teeth, findings, min_overlap=0.15):
    for tooth in teeth:
        tooth["conditions"] = []

    unassigned = []
    for finding in findings:
        matched_any = False
        for tooth in teeth:
            score = bbox_overlap_fraction(finding["bbox"], tooth["polygon"])
            if score >= min_overlap:
                tooth["conditions"].append({
                    "label": finding["label"],
                    "conf": finding["conf"],
                    "overlap": round(score, 3),
                })
                matched_any = True

        if not matched_any:
            unassigned.append(finding)

    return teeth, unassigned


def draw_case(image_path, teeth, unassigned, out_path="case_overlay.png"):
    img = cv2.imread(image_path)

    for tooth in teeth:
        poly = np.round(tooth["polygon"]).astype(np.int32)
        conditions = tooth["conditions"]

        if not conditions:
            color = HEALTHY_COLOR
            cv2.polylines(img, [poly], isClosed=True, color=color, thickness=2)
        else:
            for i, cond in enumerate(conditions):
                color = CONDITION_COLORS.get(cond["label"], (0, 0, 200))
                cv2.polylines(img, [poly], isClosed=True, color=color, thickness=2 + i)
            color = CONDITION_COLORS.get(conditions[0]["label"], (0, 0, 200))

        cx, cy = poly.mean(axis=0).astype(int)
        cv2.putText(img, tooth["tooth_id"], (cx - 10, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    for f in unassigned:
        x1, y1, x2, y2 = map(int, f["bbox"])
        cv2.rectangle(img, (x1, y1), (x2, y2), UNASSIGNED_COLOR, 1)

    cv2.imwrite(out_path, img)
    return out_path


def build_case_json(teeth, unassigned, image_path):
    return json.dumps({
        "image": image_path,
        "teeth": [
            {
                "tooth_id": t["tooth_id"],
                "conditions": t["conditions"],
            }
            for t in teeth
        ],
        "unassigned_findings": unassigned,
    }, indent=2)

CONDITION_TRANSLATIONS = {
    "Prosthesis":  {"en": "prosthesis",       "ar": "تركيبة تعويضية",  "fr": "prothèse"},
    "Root Canal":  {"en": "root canal treatment", "ar": "علاج عصب",     "fr": "traitement de canal"},
    "caries":      {"en": "caries (decay)",   "ar": "تسوس",            "fr": "carie"},
    "impaction":   {"en": "impaction",        "ar": "سن مطمور",        "fr": "dent incluse"},
    "restoration": {"en": "restoration (filling)", "ar": "حشو",        "fr": "obturation"},
    "root stump":  {"en": "root stump",       "ar": "بقايا جذر",       "fr": "reste radiculaire"},
}

UI_TEXT = {
    "en": {
        "title": "Dental Case Report",
        "healthy_summary": "{n} tooth/teeth show no detected issues.",
        "affected_summary": "{n} tooth/teeth show detected findings:",
        "tooth_line": "  - Tooth {id}: {conditions}",
        "no_findings": "No pathology was detected on any segmented tooth in this image.",
        "unassigned_note": "{n} finding(s) could not be matched to a specific tooth and require manual review.",
        "and": "and",
    },
    "ar": {
        "title": "تقرير حالة الأسنان",
        "healthy_summary": "عدد {n} من الأسنان لا يوجد بها مشاكل ظاهرة.",
        "affected_summary": "عدد {n} من الأسنان بها ملاحظات:",
        "tooth_line": "  - السن رقم {id}: {conditions}",
        "no_findings": "لم يتم رصد أي مشكلة في أي سن مقسم في هذه الصورة.",
        "unassigned_note": "يوجد {n} ملاحظة لم يتم ربطها بسن محدد وتحتاج مراجعة يدوية.",
        "and": "و",
    },
    "fr": {
        "title": "Rapport de cas dentaire",
        "healthy_summary": "{n} dent(s) ne présentent aucun problème détecté.",
        "affected_summary": "{n} dent(s) présentent des observations :",
        "tooth_line": "  - Dent {id} : {conditions}",
        "no_findings": "Aucune pathologie n'a été détectée sur les dents segmentées de cette image.",
        "unassigned_note": "{n} observation(s) n'ont pas pu être associées à une dent précise et nécessitent une vérification manuelle.",
        "and": "et",
    },
}


def translate_condition(label, lang):
    entry = CONDITION_TRANSLATIONS.get(label)
    if entry:
        return entry.get(lang, label)
    return label 


def generate_report(teeth, unassigned, lang="en"):
    t = UI_TEXT[lang]
    affected = [tooth for tooth in teeth if tooth["conditions"]]
    healthy = [tooth for tooth in teeth if not tooth["conditions"]]

    lines = [t["title"], "=" * len(t["title"]), ""]

    if not affected:
        lines.append(t["no_findings"])
    else:
        lines.append(t["affected_summary"].format(n=len(affected)))
        for tooth in affected:
            cond_labels = [translate_condition(c["label"], lang) for c in tooth["conditions"]]
            seen = []
            for c in cond_labels:
                if c not in seen:
                    seen.append(c)
            joined = f" {t['and']} ".join(seen)
            lines.append(t["tooth_line"].format(id=tooth["tooth_id"], conditions=joined))

        lines.append("")
        lines.append(t["healthy_summary"].format(n=len(healthy)))

    if unassigned:
        lines.append("")
        lines.append(t["unassigned_note"].format(n=len(unassigned)))

    return "\n".join(lines)


def generate_ai_report(teeth, unassigned, lang="en", model_name="llama-3.3-70b-versatile"):
    lang_name = {"en": "English", "ar": "Arabic", "fr": "French"}[lang]
    case_data = {
        "teeth": [{"tooth_id": t["tooth_id"], "conditions": t["conditions"]} for t in teeth],
        "unassigned_findings": unassigned,
    }

    prompt = f"""You are a dental assistant AI writing a short case summary for a patient record.
Below is structured data: each tooth (by FDI number) with any detected conditions
(caries, restoration, root canal, prosthesis, impaction, root stump).

Write a clear, professional 3-5 sentence summary in {lang_name}.
Mention which teeth are affected and what conditions were found.
Do not invent findings that are not in the data. If no findings, say the case looks healthy.
If there are unassigned findings, mention they need manual review.

Data:
{json.dumps(case_data, indent=2)}
"""

    try:
        response = GROQ_CLIENT.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[AI report failed, falling back to template: {e}]")
        return generate_report(teeth, unassigned, lang)


def generate_all_reports(teeth, unassigned, use_ai=False):
    """Returns a dict {'en': ..., 'ar': ..., 'fr': ...}"""
    if use_ai:
        return {lang: generate_ai_report(teeth, unassigned, lang) for lang in ("en", "ar", "fr")}
    return {lang: generate_report(teeth, unassigned, lang) for lang in ("en", "ar", "fr")}


if __name__ == "__main__":
    IMAGE_PATH = "44_jpg.rf.2d81c0d98b35d442ca8258b03c256921.jpg"   

    seg_model, det_model = load_models()

    teeth = run_segmentation(seg_model, IMAGE_PATH)
    findings = run_detection(det_model, IMAGE_PATH)

    teeth, unassigned = merge_case(teeth, findings)

    overlay_path = draw_case(IMAGE_PATH, teeth, unassigned)
    case_json = build_case_json(teeth, unassigned, IMAGE_PATH)

    print(case_json)
    print(f"\nOverlay written to {overlay_path}")

    reports = generate_all_reports(teeth, unassigned, use_ai=True)
    for lang, text in reports.items():
        print(f"\n{'='*40}\n[{lang}]\n{'='*40}")
        print(text)
        out_name = f"report_{lang}.txt"
        with open(out_name, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"(saved to {out_name})")