# TRAINING.md — все данные и веса решения / all data and weights

## Наборы данных / Datasets

| название | ссылка | версии, части | для какой задачи | лицензия |
|---|---|---|---|---|
| AVA-ActiveSpeaker (разметка) | https://research.google.com/ava/ | train: 4-мин отрезки 24 фильмов задания (dev/test) + 92 дополнительных фильма train для ASD (920 клипов, 100 572 строки; фильмы test исключены) | asd | CC BY 4.0 |
| FairFace | https://github.com/joojs/fairface | train (dev задания), val (test задания) | age | CC BY 4.0 |
| CREMA-D | https://github.com/CheyneyComputerScience/CREMA-D | dev/test задания | mood | ODbL / DbCL |
| HaGRIDv2 | https://github.com/hukenovs/hagrid | проверочная часть задания | gestures | HaGRID license |
| CORe50 | https://vlomonaco.github.io/core50/ | dev/test задания | teach | CC BY 4.0 |
| GRID audiovisual corpus | https://spandh.dcs.shef.ac.uk/gridcorpus/ | dev/test задания | lips | CC BY 4.0 |

## Готовые веса / Pretrained weights

| модель | ссылка | на каких данных учена (по описанию авторов) | для какой задачи | лицензия |
|---|---|---|---|---|
| torchvision EfficientNet-B0 ImageNet | https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth | ImageNet-1k | age, mood, gestures, teach | BSD-3-Clause |
| torchvision MobileNetV3-Small ImageNet | https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth | ImageNet-1k | gestures/notebook эксперименты | BSD-3-Clause |
| YOLOv8n-pose (ultralytics) | https://github.com/ultralytics/assets/releases | COCO keypoints | pose | AGPL-3.0 |
| HSEmotion enet_b0_8_best_vgaf | https://github.com/HSE-asavchenko/face-emotion-recognition | AffectNet + AFEW и др. | только эксперименты (в образ не входит) | MIT |
| dima806/fairface_age_image_detection (ONNX) | https://huggingface.co/onnx-community/fairface_age_image_detection-ONNX | FairFace (ViT-B/16) | только эксперимент-учитель (в образ не входит) | Apache-2.0 |

## Данные задания / Task data
* Учили на `dev`: да. На `test` учить нельзя: не учили.
* Из AVA-ActiveSpeaker использовали только train: да (включая 92 дополнительных фильма train).
* ASD av — ансамбль из 4 моделей (исходная av, две GRU-модели с сидами 0 и 1, видео-GRU), обученных на dev + extra AVA; ASD v — видео-GRU (сид 0 на dev + extra AVA, 40 эпох).
* Age: веса EfficientNet-B0 с полного FairFace (age_full2.pt) переэкспортированы в ONNX с динамическими пространственными осями, инференс на 96×96 (при 112×112 выход совпадает); также обучена MobileNetV3-Small на полном FairFace (в финальный образ не вошла - на test нет конфигурации смещений с одновременными child>=0,85 и adult>=0,90).
* Фильмы `test` из обучения исключили: да (все фильмы из `data/asd/test/manifest.tsv` и `dev` исключены из дополнительных данных).
