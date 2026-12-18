# Detecção de Lesões Mamárias em Ultrassom (BUS-BRA): Dois Estágios vs. Estágio Único sob Divisão por Paciente

**Autor:** Cláudio Roberto Silveira Eloy Junior  
**Curso:** Engenharia de Computação — Universidade Federal do Recôncavo da Bahia (UFRB)  
**Disciplina:** Tópico Especial em Computação Gráfica / Visão Computacional (2026.2)

---

## Visão Geral

Este repositório contém o código reprodutível, os relatórios de auditoria e avaliação, e o manuscrito em LaTeX no padrão da SBC (`paper/Detecção de Lesões Mamárias em Ultrassom.tex` / `.pdf`) comparando detectores de dois estágios (**Faster R-CNN**) e de estágio único (**SSD300-VGG16** e **YOLO11s**) contra linhas de base clássica (**Otsu**) e neural congelada (**Faster R-CNN congelado**) no conjunto público brasileiro **BUS-BRA** (Gómez-Flores et al., *Medical Physics*, 2024).

### Pontos Metodológicos Principais
- **Auditoria prévia dos dados:** `scripts/01_audit_busbra.py` verifica contagem, resoluções, classes, aparelhos, divergência `BBOX` vs. máscara (`bus_0845-s`, IoU = 0,371), 4 divergências de altura no CSV e vazamento de pacientes nas colunas `valid_*` oficiais.
- **Divisão estrita por paciente:** `scripts/02_create_splits.py` gera `data/processed/busbra_splits.csv` agrupado por `Case` (1.064 pacientes; 70%/15%/15%, semente `2026`, **0 pacientes compartilhados**) com caixas derivadas das máscaras verificadas.
- **Variabilidade entre sementes:** todas as 4 configurações neurais foram treinadas com **3 sementes fixas (`42, 123, 2026`)**, reportando média ± desvio padrão amostral.
- **Métricas alinhadas ao problema:** `mAP@0.50`, `mAP@0.50:0.95`, `AP50` por classe, localização pura (`loc_AP50`) e **Sensibilidade (Recall) / F1 da classe maligna** em limiar travado exclusivamente na validação.
- **Linhas de base e orçamento alinhado:** Otsu clássico + Faster R-CNN com *backbone* congelado, mesmo split, 30 épocas e *data augmentation* alinhado (flip horizontal + variação fotométrica leve; sem flip vertical, *Mosaic* ou *MixUp*).
- **Análise de erros e limitações:** decomposição sistemática de falhas, estratificação por escala/aparelho/BI-RADS/histologia e discussão explícita de limitações no artigo.

---

## Estrutura do Repositório

```text
projeto-final-busbra/
├── README.md
├── requirements.txt                # Versões fixadas (PyTorch 2.6.0+cu124, TorchVision 0.21.0, Ultralytics 8.4.239)
├── .gitignore
├── data/
│   ├── raw/BUSBRA/                 # Baixado do Zenodo (não versionado no git)
│   └── processed/
│       ├── busbra_splits.csv       # Partição congelada por paciente (semente 2026)
│       └── split_summary.json
├── scripts/
│   ├── metrics_utils.py            # Avaliador independente unificado (AP, mAP, Recall/F1)
│   ├── 01_audit_busbra.py          # Auditoria completa dos dados + figuras diagnósticas
│   ├── 02_create_splits.py         # Caixas das máscaras + divisão por paciente + exportação YOLO
│   ├── 03_baseline_otsu.py         # Linha de base clássica de localização (Otsu)
│   ├── 04_train_torchvision.py     # Faster R-CNN (congelado + FT) e SSD300-VGG16
│   ├── 05_train_yolo.py            # YOLO11s com augmentation alinhado
│   └── 06_evaluate_and_analyze.py  # Avaliação unificada, decomposição de erros e figuras
├── outputs/
│   ├── audit/                      # Relatórios e figuras da auditoria prévia
│   ├── runs/                       # Metadados de treino, curvas e benchmarks de FPS
│   ├── predictions/                # Predições padronizadas em JSON (val e test)
│   └── evaluation/                 # Tabelas finais (CSV/JSON) e figuras em 300 DPI
└── paper/
    ├── Detecção de Lesões Mamárias em Ultrassom.tex  # Manuscrito SBC (12 páginas)
    ├── Detecção de Lesões Mamárias em Ultrassom.pdf  # PDF compilado pronto para entrega
    ├── referencias.bib             # Referências primárias verificadas
    ├── sbc-template.sty            # Estilo oficial SBC
    ├── sbc.bst                     # Estilo bibliográfico SBC
    └── figures/                    # Figuras incluídas no manuscrito
```

---

## Ambiente e Reprodução Passo a Passo

### Hardware utilizado nos experimentos originais
- **CPU:** AMD Ryzen 5 5600 (6C/12T) | **RAM:** 16 GB | **GPU:** NVIDIA GeForce RTX 3060 Ti (8 GB VRAM) | **SO:** Windows 11
- **Python:** 3.11.9 | **PyTorch:** `2.6.0+cu124` | **TorchVision:** `0.21.0+cu124` | **Ultralytics:** `8.4.239`

### 1. Criar ambiente virtual e instalar dependências fixadas
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Baixar e extrair a base BUS-BRA (Zenodo, CC BY 4.0)
Baixe `BUSBRA.zip` em https://zenodo.org/records/8231412 (`MD5: 1F8B2BE6476D58FC97BFB5E5A1EA9BAB`) e extraia em `data/raw/BUSBRA/`.

### 3. Executar o pipeline completo (sementes fixadas)
```powershell
# 1. Auditoria prévia
python scripts/01_audit_busbra.py

# 2. Split congelado por paciente (semente 2026) + exportação YOLO
python scripts/02_create_splits.py

# 3. Baseline clássica (Otsu)
python scripts/03_baseline_otsu.py

# 4. YOLO11s (3 sementes, 30 épocas, augmentation alinhado)
python scripts/05_train_yolo.py --seeds 42 123 2026 --epochs 30 --imgsz 512

# 5. SSD300-VGG16 e Faster R-CNN (congelado + fine-tuning, 3 sementes, 30 épocas)
python scripts/04_train_torchvision.py --models ssd300_vgg16 fasterrcnn_frozen fasterrcnn_ft --seeds 42 123 2026 --epochs 30 --cooldown 15

# 6. Avaliação unificada no teste, decomposição de erros e geração das figuras (300 DPI)
python scripts/06_evaluate_and_analyze.py
```

*(Todos os scripts resolvem caminhos automaticamente via `Path(__file__).resolve().parent.parent`, funcionando diretamente após `git clone` em qualquer diretório ou sistema operacional.)*

### 4. Compilar o artigo em LaTeX (opcional)
```powershell
cd paper
pdflatex "Detecção de Lesões Mamárias em Ultrassom.tex"
bibtex "Detecção de Lesões Mamárias em Ultrassom"
pdflatex "Detecção de Lesões Mamárias em Ultrassom.tex"
pdflatex "Detecção de Lesões Mamárias em Ultrassom.tex"
```

---

## Resumo dos Resultados no Teste (3 sementes: `42, 123, 2026`)

| Modelo | mAP@0.50 | mAP@0.50:0.95 | AP50 (B / M) | `loc_AP50` | Recall Mal. *(val-thr)* | F1 Mal. | FPS (RTX 3060 Ti) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Otsu (Clássica, CPU)** | — | — | — | `0,036` | — | — | 55,1 |
| **Faster R-CNN Congelado (Base)** | `0,807 ± 0,007` | `0,504 ± 0,018` | `0,889 / 0,726` | `0,951` | `0,695 ± 0,038` | `0,651 ± 0,029` | 25,8 ± 1,5 |
| **YOLO11s (1-Est.)** | `0,739 ± 0,031` | `0,508 ± 0,033` | `0,850 / 0,628` | **`0,971`** | **`0,756 ± 0,038`** | `0,685 ± 0,013` | 61,5 ± 17,1 |
| **SSD300-VGG16 (1-Est.)** | `0,831 ± 0,022` | `0,493 ± 0,018` | `0,902 / 0,761` | `0,951` | `0,713 ± 0,078` | `0,686 ± 0,031` | **85,6 ± 2,3** |
| **Faster R-CNN Fine-Tuning (2-Est.)** | **`0,854 ± 0,020`** | **`0,578 ± 0,024`** | **`0,929 / 0,779`** | `0,968` | `0,720 ± 0,047` | **`0,710 ± 0,013`** | 26,2 ± 1,4 |

---

## Citação da Base de Dados

> Gómez-Flores, W., Gregorio-Calas, M. J., & Pereira, W. C. A. (2024). *BUS-BRA: A Breast Ultrasound Dataset for Assessing Computer-Aided Diagnosis Systems*. Medical Physics, 51(4), 3110–3123. DOI: `10.1002/mp.16812`.
