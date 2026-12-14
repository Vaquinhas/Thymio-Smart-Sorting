"""train_classifier.py — v1.1 | Classificador de objetos da arena (cubo / cilindro / lixo).

Lê as sessões gravadas com vision.py (tecla g), já revistas à mão:
    dataset_sessao1/  dataset_sessao2/  dataset_sessao3/ ...
        cube/*.png  cylinder/*.png  plain/*.png   (uncertain/ é ignorada)
        index.csv   (etiqueta dada pela regra no momento da gravação)

A etiqueta VERDADEIRA é a pasta onde a imagem está (depois da revisão).

Avaliação "deixar uma sessão de fora": treina com as outras sessões e testa na que ficou
de fora (luz/dia que o modelo nunca viu). Em cada sessão de teste compara:
    - REGRA  : a etiqueta que a visão atual deu (coluna 'etiqueta' do index.csv)
    - MODELO : Random Forest sobre características de cor, forma e textura
No fim treina o modelo final com TODAS as sessões e guarda-o em classifier.joblib.

Utilização:
    python train_classifier.py                       # usa todas as pastas dataset_sessao*
    python train_classifier.py --sessions dataset_sessao1 dataset_sessao2 dataset_sessao3
Requer: pip install scikit-learn joblib

v1.1: as características (crop_features) passaram para o vision.py v4.3, para o treino e
a classificação em tempo real usarem exatamente o mesmo código. Mesmo cálculo da v1.0:
o classifier.joblib já treinado continua válido.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from vision import crop_features  # as MESMAS características que a visão usa em tempo real

CLASSES = ['cube', 'cylinder', 'plain']
HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / 'classifier.joblib'
REPORT_FILE = HERE / 'treino_resultados.txt'


# ============================================================
# DADOS
# ============================================================

def load_session(folder: Path):
    """Imagens, etiqueta verdadeira (pasta) e etiqueta da regra (index.csv)."""
    rule = {}
    index = folder / 'index.csv'
    if index.exists():
        with open(index, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                rule[Path(row['ficheiro']).name] = row['etiqueta']
    X, y, r = [], [], []
    for k in CLASSES:
        for p in sorted((folder / k).glob('*.png')):
            img = cv2.imread(str(p))
            if img is None:
                continue
            X.append(crop_features(img))
            y.append(k)
            r.append(rule.get(p.name, '?'))
    return np.array(X), np.array(y), np.array(r)


def report(name, y_true, y_pred):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    labels = CLASSES
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    lines = [f'  {name}: exatidao={acc:.3f}  F1 macro={f1:.3f}',
             '    real \\ previsto  ' + '  '.join(f'{c:>8}' for c in labels)]
    for c, row in zip(labels, cm):
        lines.append(f'    {c:>16}  ' + '  '.join(f'{v:>8}' for v in row))
    return lines, acc, f1


def main():
    ap = argparse.ArgumentParser(description='Treino do classificador cubo/cilindro/lixo')
    ap.add_argument('--sessions', nargs='*', help='pastas das sessoes (por omissao: dataset_sessao*)')
    args = ap.parse_args()
    from joblib import dump
    from sklearn.ensemble import RandomForestClassifier

    folders = [Path(s) for s in args.sessions] if args.sessions else sorted(HERE.glob('dataset_sessao*'))
    if len(folders) < 2:
        raise SystemExit('Sao precisas pelo menos 2 sessoes (dataset_sessao1, dataset_sessao2, ...).')
    data = {}
    for f in folders:
        X, y, r = load_session(f)
        counts = {k: int((y == k).sum()) for k in CLASSES}
        print(f'{f.name}: {len(y)} recortes {counts}')
        if len(y):
            data[f.name] = (X, y, r)

    out = ['Classificador cubo / cilindro / lixo — deixar uma sessao de fora', '']
    summary = []
    for test in data:
        Xtr = np.vstack([data[s][0] for s in data if s != test])
        ytr = np.concatenate([data[s][1] for s in data if s != test])
        Xte, yte, rte = data[test]
        model = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=0, n_jobs=-1)
        model.fit(Xtr, ytr)
        out.append(f'Teste em {test} ({len(yte)} recortes), treino nas restantes:')
        known = rte != '?'
        l_rule, a_rule, f_rule = report('REGRA ', yte[known], np.where(rte[known] == 'uncertain', 'plain', rte[known]))
        l_mod, a_mod, f_mod = report('MODELO', yte, model.predict(Xte))
        out += l_rule + l_mod + ['']
        summary.append((test, a_rule, f_rule, a_mod, f_mod))
    out.append('Resumo (exatidao / F1 macro):')
    for t, ar, fr, am, fm in summary:
        out.append(f'  {t}: regra {ar:.3f} / {fr:.3f}   modelo {am:.3f} / {fm:.3f}')
    a = np.array([s[1:] for s in summary])
    out.append(f'  MEDIA: regra {a[:,0].mean():.3f} / {a[:,1].mean():.3f}   modelo {a[:,2].mean():.3f} / {a[:,3].mean():.3f}')

    # Modelo final com todas as sessões.
    X = np.vstack([d[0] for d in data.values()])
    y = np.concatenate([d[1] for d in data.values()])
    final = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=0, n_jobs=-1).fit(X, y)
    dump({'model': final, 'classes': CLASSES, 'version': '1.0'}, MODEL_FILE)
    out += ['', f'Modelo final treinado com {len(y)} recortes: {MODEL_FILE.name}']

    text = '\n'.join(out)
    print('\n' + text)
    REPORT_FILE.write_text(text, encoding='utf-8')
    print(f'\nRelatorio guardado em {REPORT_FILE.name}')


if __name__ == '__main__':
    main()