from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from ultralytics import YOLO
import cv2
import os

@dataclass(frozen=True)
class VisionResult:
    enabled: bool
    ok: bool
    message: str
    detections: tuple[str, ...] = ()
    annotated_image_path: str | None = None

# Dossiers pour le modèle et les résultats
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "pill_detector.pt"
OUTPUT_DIR = BASE_DIR / "static" / "detections"

# Création du dossier de sortie s'il n'existe pas
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    if MODEL_PATH.exists():
        model = YOLO(MODEL_PATH)
    else:
        model = None
except Exception:
    model = None

def process_image(image_path: str | Path) -> VisionResult:
    """Utilise le modèle YOLO pour détecter et annoter l'image."""
    if model is None:
        return VisionResult(
            enabled=False,
            ok=False,
            message=f"Modèle '{MODEL_PATH.name}' introuvable.",
            detections=(str(image_path),),
        )

    try:
        # Exécution de la détection
        results = model(image_path)
        
        detections = []
        annotated_path = None
        
        for result in results:
            # Récupération des noms de classes détectées
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                confidence = float(box.conf[0])
                detections.append(f"{class_name} ({confidence:.2f})")
            
            # Génération de l'image annotée
            annotated_frame = result.plot()  # Retourne un tableau numpy (BGR)
            
            # Sauvegarde de l'image annotée
            filename = f"det_{Path(image_path).name}"
            save_path = OUTPUT_DIR / filename
            cv2.imwrite(str(save_path), annotated_frame)
            annotated_path = f"detections/{filename}"

        if not detections:
            return VisionResult(
                enabled=True,
                ok=True,
                message="Aucun médicament détecté.",
                detections=(),
                annotated_image_path=annotated_path # On renvoie quand même l'image (vide de boxes)
            )

        return VisionResult(
            enabled=True,
            ok=True,
            message=f"Détecté : {', '.join(detections)}",
            detections=tuple(detections),
            annotated_image_path=annotated_path
        )

    except Exception as e:
        return VisionResult(
            enabled=True,
            ok=False,
            message=f"Erreur d'analyse : {str(e)}",
            detections=(str(image_path),),
        )
