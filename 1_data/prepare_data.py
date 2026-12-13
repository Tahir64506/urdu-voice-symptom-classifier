"""Turn DDXPlus (English release) patient records into symptom sentences.

Put these in one folder and run:  python prepare_data.py --data <folder>
  release_evidences.json, release_conditions.json,
  release_validate_patients.zip, release_test_patients.zip
  (release_train_patients.zip is optional; the other two hold enough patients)
Writes train.csv, validation.csv, test.csv (columns: text, label).
"""
import argparse, ast, json, random
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
PER_CONDITION = 5000          # 18 conditions x 5000 = up to 90,000 patients
CONDITIONS = [
    "URTI", "Influenza", "Pneumonia", "Bronchitis", "Viral pharyngitis", "Acute laryngitis",
    "Acute otitis media", "Acute rhinosinusitis", "Allergic sinusitis", "GERD",
    "Bronchospasm / acute asthma exacerbation", "Acute COPD exacerbation / infection",
    "Tuberculosis", "Anemia", "Panic attack", "Cluster headache", "Anaphylaxis", "Whooping cough",
]

# Yes/no evidences, written the way a patient would say them.
PHRASES = """
E_91|I have a fever
E_53|I have pain
E_159|I lost consciousness
E_129|I have a skin problem such as a rash or redness
E_154|my skin is much paler than usual
E_155|my heart is racing or skipping beats
E_210|I have thrown up blood
E_140|my stools have been black
E_51|I have diarrhea
E_75|I feel like I am choking
E_89|I feel tired all the time and my sleep is not restful
E_114|I have been more irritable than usual
E_82|I feel dizzy and about to faint
E_148|I feel nauseous
E_94|I have chills and shivering
E_220|my pain gets worse when I breathe deeply
E_161|I have lost my appetite or get full quickly
E_179|I have seen bright red blood in my stool
E_162|I have lost weight without trying
E_173|I have a burning feeling going from my stomach up to my throat
E_33|my pain gets better when I lean forward
E_218|my symptoms get worse with exertion and better with rest
E_93|I have numbness or tingling in my feet
E_66|I have trouble breathing
E_163|I have vaginal discharge
E_30|my abdomen feels bloated
E_127|my eyes are watering a lot
E_181|I have a blocked or runny nose
E_88|I am so tired that I cannot do my usual activities
E_43|I had a fit with muscle jerking or went blank
E_156|I have had weakness on one side of my face
E_144|my muscles ache all over
E_216|my pain gets worse when I move
E_201|I have a cough
E_217|my symptoms are worse lying down and better sitting up
E_215|my symptoms get worse after eating
E_64|I get out of breath with very little effort
E_96|I have gained weight recently
E_16|I feel anxious
E_50|I am sweating much more than usual
E_97|I have a sore throat
E_9|my lymph nodes are swollen or painful
E_76|I feel lightheaded
E_102|I came because of high blood pressure
E_65|I have difficulty swallowing
E_74|my eyes are red
E_205|I cannot open my mouth properly or it hurts to open it
E_63|I have difficulty speaking
E_128|I have had brief moments when I could not breathe or speak
E_190|I am producing more saliva than usual
E_39|I have been feeling confused
E_212|my voice has become hoarse or changed
E_206|I have painful mouth ulcers
E_52|I am seeing double
E_203|I have severe coughing fits
E_38|my jaw is painful or weak
E_172|I have trouble opening my eyelids
E_84|my arms or legs feel weak
E_90|my weakness gets worse with tiredness or stress
E_211|I have vomited or retched several times
E_166|I vomited after coughing
E_112|my breathing is noisy after coughing
E_178|I have unusual bleeding or bruising
E_151|I have swelling on my body
E_45|I have been coughing up blood
E_194|I make a high pitched sound when breathing in
E_83|the muscles of my face or eyes feel weak
E_157|I have numbness or tingling in my arms, legs and around my mouth
E_176|I have had weakness in my limbs or face
E_42|I ate or touched something I am allergic to
E_214|I wheeze when I breathe out
E_150|I can still pass stool or gas
E_32|my appetite has gone down
E_221|my pain gets worse with coughing or straining
E_202|my cough ends with a whooping sound
E_219|my symptoms are worse at night
E_196|I had surgery in the last month
E_170|my eyes are very itchy
E_77|I am coughing up more phlegm or coloured phlegm
E_13|my symptoms have worsened over the last two weeks with less and less effort
E_14|I have chest pain even at rest
E_169|my nose or the back of my throat is itchy
E_177|I have had numbness or tingling in my body
E_175|I feel unwell with new tiredness and body aches
E_174|I have been losing weight or my appetite
E_145|my periods are very heavy or long
E_92|my cheeks suddenly turned red
E_192|my neck muscles stop me from turning my head
E_188|I have pale stools and dark urine
E_164|my heartbeat is very irregular
E_193|I have muscle spasms
E_168|I have trouble keeping my tongue in my mouth
E_180|I cannot control the direction of my eyes
E_67|I wake up at night choking or short of breath
E_78|I drink too much alcohol
E_146|I take blood thinning medicine
E_171|I feel detached from my body or surroundings
E_111|I feel like I am going to die
E_182|I have yellow or green discharge from my nose
E_103|I have lost my sense of smell
E_23|I stop breathing for short periods in my sleep
E_105|I have had a heart attack or angina
E_108|I have poor blood circulation
E_104|I have high blood pressure
E_79|I smoke cigarettes
E_71|I have high cholesterol
E_41|I was recently near someone with similar symptoms
E_100|I take hormones
E_69|I have diabetes
E_167|I am or may be pregnant
E_115|I had unprotected sex with more than one partner recently
E_70|I am very overweight
E_10|I have been taking anti-inflammatory painkillers
E_165|someone in my family has had a collapsed lung
E_8|I am on dialysis
E_25|someone in my family has cluster headaches
E_184|I take medicine that widens blood vessels
E_185|I have had a head injury
E_99|I or my family have a history of migraine
E_107|I have had a stroke
E_226|I get allergies more easily than most people
E_62|I regularly take stimulant drugs
E_49|I attend or work at a daycare
E_95|I have Parkinson's disease
E_37|I have cancer that has spread
E_153|I am being treated for weak bones
E_124|I have asthma or have used an inhaler before
E_98|I have a hiatal hernia
E_116|I had a cold in the last two weeks
E_48|I live with four or more people
E_2|I have HIV
E_227|my immune system is weak
E_61|I inject drugs
E_47|I have Crohn's disease or ulcerative colitis
E_27|I have had a sexually transmitted infection
E_143|I exercise regularly
E_191|I used to smoke
E_208|I am underweight
E_126|I have liver cirrhosis
E_189|I had sex with an HIV positive partner in the last year
E_7|my diet is poor
E_24|I have been told before that I have anemia
E_26|someone in my family has anemia
E_113|I have chronic kidney failure
E_160|I was born early or had problems at birth
E_28|someone in my family has myasthenia gravis
E_20|I have rheumatoid arthritis
E_80|I have had depression
E_40|I was near someone with whooping cough
E_0|I recently had a viral infection
E_1|I was recently given antibiotics for an ear infection
E_34|I have cancer
E_209|my vaccinations are up to date
E_139|I have a heart defect
E_19|I have an overactive thyroid
E_31|I have severe COPD
E_22|I have a heart valve problem
E_60|I often have energy drinks
E_35|I often drink coffee or tea
E_213|I recently took a decongestant or stimulant
E_12|I have a severe food allergy
E_44|I take steroid medicine
E_4|I or someone in my family has had croup
E_81|I have long term anxiety
E_109|I have had a blood clot in a deep vein
E_110|I could not get up for more than three days in the last month
E_17|I am of Asian descent
E_18|I have cystic fibrosis
E_118|I have had pneumonia before
E_123|I have COPD
E_207|I live in a big city
E_86|allergies or eczema run in my family
E_87|asthma runs in my family
E_141|my periods started before age 12
E_11|I breastfed a child for more than nine months
E_186|I have sleep apnea
E_106|I have heart failure
E_158|I have a hormone disorder
E_187|I ate tuna or Swiss cheese before this started
E_6|I have chronic pancreatitis
E_125|I have had acid reflux before
E_21|I have had a collapsed lung before
E_222|I breathe in other people's smoke every day
E_15|I started an antipsychotic medicine this week
E_147|I was recently given injected medicine in hospital
E_137|I have had lymph nodes removed
E_149|I take a calcium channel blocker
E_197|I have a kidney problem that loses protein
E_3|I have had pericarditis
E_29|mental illness runs in my family
E_225|my close family had heart disease before age 50
E_73|I was near someone with Ebola in the last month
E_101|I was in hospital for asthma in the past year
E_46|I have had two or more asthma attacks in the past year
E_119|I have chronic sinusitis
E_72|I have had a COPD flare up in the past year
E_198|I work in farming
E_200|I work in mining
E_199|I work in construction
E_121|the wall inside my nose is bent
E_120|I have growths in my nose
E_142|my mother has asthma
E_195|I live in the suburbs
E_183|I live in a rural area
E_224|someone in my family has had lung cancer
E_223|someone in my family has had pancreatic cancer
E_5|I have had fluid in my lungs
E_138|I have fibromyalgia
"""
PHRASES = dict(line.split("|", 1) for line in PHRASES.strip().splitlines())

# Absent symptoms that get said out loud as "no ..." (keeps negation in the data).
NEGATIONS = {"E_91": "I do not have a fever", "E_201": "I do not have a cough",
             "E_97": "I do not have a sore throat", "E_66": "I have no trouble breathing"}

OPENERS = ["I am {age} years old and {sex}.", "Age {age}, {sex}.",
           "I am a {age} year old {sex}.", "Doctor, I am {sex} and my age is {age}."]
JOINERS = [". ", " and ", ". Also, "]


# clearer wording for the dataset's translated terms
PLAIN = {
    "sensitive": "tender", "a knife stroke": "stabbing", "a cramp": "cramping", "a pulse": "throbbing",
    "heartbreaking": "tearing", "haunting": "nagging", "tedious": "dull", "scary": "frightening",
    "palace": "roof of the mouth", "back of head": "head at the back", "top of the head": "head at the top",
    "epigastric": "upper stomach", "hypochondrium": "upper belly", "iliac fossa": "lower belly",
    "renal fossa": "kidney area", "ischio jambier": "hamstring",
}


def side(word):
    """'ankle(R)' -> 'right ankle'"""
    for tag, name in (("(R)", "right "), ("(L)", "left ")):
        if word.endswith(tag):
            base = word[:-len(tag)].strip()
            return name + PLAIN.get(base, base)
    return PLAIN.get(word, word)


def level(n):
    return "mild" if n <= 3 else "moderate" if n <= 6 else "severe"


def to_text(row, ev, rng, level_name="hard"):
    values = {}
    for item in ast.literal_eval(row["EVIDENCES"]):
        code, _, value = item.partition("_@_")
        values.setdefault(code, []).append(value)

    def words(code, skip=("nowhere", "NA", "N")):
        out = []
        for v in values.get(code, []):
            meaning = ev[code]["value_meaning"].get(v, {}).get("en", v)
            if meaning not in skip:
                out.append(side(meaning))
        return out[:3]

    def number(code):
        v = values.get(code, [""])[0]
        return int(v) if v.isdigit() else 0

    # each entry: (sentence piece, codes it came from)
    parts = [(PHRASES[c], {c}) for c in values if c in PHRASES and not (c == "E_53" and "E_55" in values)]
    # multi-choice and scale evidences
    if where := words("E_55"):
        kind = words("E_54")
        text = f"I have pain in my {', '.join(where)}"
        if kind:
            text += f", it feels {', '.join(kind)}"
        if number("E_56"):
            text += f", the pain is {level(number('E_56'))}"
        if number("E_59") >= 7:
            text += ", it started suddenly"
        parts.append((text, {"E_53", "E_54", "E_55", "E_56", "E_59"}))
    if spread := words("E_57"):
        parts.append((f"the pain spreads to my {', '.join(spread)}", {"E_57"}))
    if rash := words("E_133"):
        colour = words("E_130")
        parts.append((f"I have a {colour[0] + ' ' if colour else ''}rash on my {', '.join(rash)}", {"E_129", "E_133"}))
        if number("E_136") >= 4:
            parts.append(("the rash is very itchy", {"E_136"}))
    if swelling := words("E_152"):
        parts.append((f"I have swelling in my {', '.join(swelling)}", {"E_151", "E_152"}))
    if travel := words("E_204"):
        parts.append((f"I recently travelled to {travel[0]}", {"E_204"}))

    negatives = [sentence for code, sentence in NEGATIONS.items() if code not in values]
    if level_name == "full":
        parts = [text for text, _ in parts] + [n for n in negatives if rng.random() < 0.4]
    else:
        # A real patient says only a few things: the main complaint, a few other
        # symptoms, now and then one item of history and one "no ..." statement.
        def is_history(codes):
            return all(ev[c]["is_antecedent"] for c in codes)
        main_code = row["INITIAL_EVIDENCE"]
        first = [p for p in parts if main_code in p[1]][:1]
        others = [p for p in parts if p not in first and not is_history(p[1])]
        history = [p for p in parts if p not in first and is_history(p[1])]
        chosen = first + rng.sample(others, min(rng.randint(1, 3), len(others)))
        if history and rng.random() < 0.25:
            chosen.append(rng.choice(history))
        parts = [text for text, _ in chosen]
        if negatives and rng.random() < 0.3:
            parts.append(rng.choice(negatives))

    rng.shuffle(parts)
    opener = rng.choice(OPENERS).format(age=row["AGE"], sex={"M": "male", "F": "female"}[row["SEX"]])
    body = parts[0]
    for p in parts[1:]:
        join = rng.choice(JOINERS)
        body += join + (p[0].upper() + p[1:] if join == ". " else p)
    return f"{opener} {body[0].upper() + body[1:]}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--out", default=".")
    ap.add_argument("--level", choices=["hard", "full"], default="hard",
                    help="hard: a few details per patient; full: every detail (too easy)")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    ev = json.loads((data / "release_evidences.json").read_text(encoding="utf-8"))
    cond = json.loads((data / "release_conditions.json").read_text(encoding="utf-8"))
    # patient files may name a condition in French or English; map both to English
    names = {}
    for c in cond.values():
        names[c["condition_name"]] = names[c["cond-name-eng"]] = c["cond-name-eng"]

    frames = []
    for split in ("train", "validate", "test"):
        path = data / f"release_{split}_patients.zip"
        if not path.exists():
            print("skipping", path.name)
            continue
        df = pd.read_csv(path, compression="zip")
        df["label"] = df["PATHOLOGY"].map(names)
        frames.append(df[df["label"].isin(CONDITIONS)])
    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1, random_state=SEED).groupby("label").head(PER_CONDITION)

    missing = set(CONDITIONS) - set(df["label"])
    if missing:
        raise SystemExit(f"No patients found for: {sorted(missing)}")
    if not str(df["EVIDENCES"].iloc[0]).startswith("['E_"):
        raise SystemExit("These patient files are not the English release (expected E_ codes).")

    rng = random.Random(SEED)
    df["text"] = [to_text(r, ev, rng, args.level) for r in df.to_dict("records")]
    df = df.drop_duplicates("text")[["text", "label"]]

    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=SEED)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        part.to_csv(out / f"{name}.csv", index=False)
        print(name, len(part))
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
