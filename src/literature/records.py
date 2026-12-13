"""Phase A - literature matrix, novelty matrix and BibTeX source of truth.

verification status
  VERIFIED-WEB    title/authors/venue/DOI checked against Crossref, the publisher page or the official repository
                  during the authoring session (2 Dec 2026)
  VERIFIED-PDF    read from the full-text PDF supplied by the author (bibliographic data as printed in the PDF)
  PARTIAL         existence verified, but at least one field (authors / pages / DOI) could not be confirmed
  STANDARD-RECORD well-known methodological reference; bibliographic data from the standard record, DOI to be
                  re-confirmed with  python tools/verify_references.py  (Crossref) before submission
  NOT-VERIFIED    venue or authorship could not be established -> kept in the matrix, NOT cited in the manuscript
"""
from __future__ import annotations

R = []


def add(key, status, bib_type, fields, *, dataset="", n="", arch="", protocol="", metrics="", findings="",
        limitations="", open_q="", topic=""):
    R.append({"key": key, "status": status, "bib_type": bib_type, **fields, "dataset": dataset, "sample_count": n,
              "architecture": arch, "protocol": protocol, "metrics": metrics, "main_findings": findings,
              "limitations": limitations, "unsolved_questions": open_q, "topic": topic})


# ---------------------------------------------------------------- author-supplied full texts (read in full)
add("HernandezDominguez2023", "VERIFIED-PDF", "article", dict(
    title="Modelo para la detección de ataques de phishing contra el servicio de correo electrónico (Model for phishing email detection)",
    author="Hern{\\'a}ndez Dom{\\'i}nguez, Antonio and Baluja Garc{\\'i}a, Walter", journal="Revista Cubana de Ciencias Inform{\\'a}ticas",
    year="2023", volume="17", number="Especial UCIENCIA I", pages="132--147", doi="", url="http://rcci.uci.cu"),
    dataset="Enron (random inbox folders) + SpamAssassin ham; Nazario + SpamAssassin phishing", n="see paper (several thousand)",
    arch="supervised ML feature model (several classifiers)", protocol="single pooled split", metrics="accuracy, F1",
    findings="best F1 98.02% on pooled corpora", limitations="phishing and legitimate classes come from different corpora (source-label confound); no cross-corpus test",
    open_q="does the model detect phishing or corpus origin?", topic="phishing email ML")
add("Burita2021", "VERIFIED-PDF", "article", dict(
    title="Analysis of phishing emails", author="Burita, Ladislav and Matoulek, Petr and Halouzka, Kamil and Kozak, Pavel",
    journal="AIMS Electronics and Electrical Engineering", year="2021", volume="5", number="1", pages="93--116",
    doi="10.3934/electreng.2021006"),
    dataset="200 e-mails from two personal accounts (2 months)", n="200", arch="text analytics (Tovek), descriptive statistics",
    protocol="qualitative segmentation", metrics="frequencies", findings="taxonomy of lure types (business, charity, fund, transfer)",
    limitations="tiny private sample; no detector", open_q="lure taxonomies as interpretable evidence", topic="phishing content analysis")
add("Patel_ML_Phishing", "NOT-VERIFIED", "misc", dict(
    title="Machine Learning Techniques for Phishing Email Detection", author="Patel, Chirag Girishchandra", year="n.d.", doi=""),
    dataset="survey; no new experiment", arch="survey of ML/DL/Transformers", findings="narrative review",
    limitations="venue and date not identifiable from the supplied PDF -> not cited", topic="survey")
add("Ribeiro2024", "VERIFIED-PDF", "article", dict(
    title="Eyes on phishing emails: an eye-tracking study", author="Ribeiro, Liliana and Guedes, In{\\^e}s Sousa and Cardoso, Carla Sofia",
    journal="Journal of Experimental Criminology", year="2024", volume="22", pages="189--211", doi="10.1007/s11292-024-09648-3",
    note="year and volume as printed in the PDF header; published online 12 Nov. 2024"),
    dataset="28 e-mails (13 phishing, 13 legitimate, 2 control)", n="70 participants", arch="quasi-experimental eye-tracking",
    protocol="two groups x 15 e-mails", metrics="fixation time / count", findings="more fixations on the sender area for phishing; fixations not correlated with accuracy",
    limitations="small sample, single country", open_q="sender evidence as a human-salient cue", topic="human factors")
add("Mandela2026", "VERIFIED-PDF", "article", dict(
    title="Hybrid {CNN-LSTM} model for phishing email detection", author="Mandela, Ngaira and Mwendwa, Gideon and Etyang, Felix",
    journal="Journal of Electrical Systems and Information Technology", year="2026", volume="13", pages="45",
    doi="10.1186/s43067-026-00353-x"),
    dataset="Enron (legitimate) + Nazario (phishing), augmented with synthetic data", n="10,000 (5,000/5,000)",
    arch="CNN-LSTM + metadata/URL/sender features; stacking/bagging", protocol="stratified 80/20 random split",
    metrics="acc 96.86, P 95.09, R 96.98, F1 96.02, AUC 0.99", findings="hybrid beats CNN, LSTM, RF",
    limitations="class == corpus (Enron vs Nazario) -> source-label confound; synthetic augmentation; random split",
    open_q="performance under leave-one-corpus-out", topic="deep learning")
add("Pallapu2025", "PARTIAL", "article", dict(
    title="PhishGuard -- {AI} Phishing Email \\& {URL} Detector", author="Pallapu, Srinivasarao and Mounika, Palamarri and Vishanvi, Akula and Rishitha, Pamula",
    journal="International Journal of Data Science and IoT Management System", year="2025", doi="", note="ISSN 3068-272X"),
    dataset="PhishTank, SpamAssassin, open-source repositories", arch="ML/NLP web system (Flask/React)",
    metrics="acc 96.8, P 95.4, R 97.2, F1 96.3", limitations="protocol and split not specified", topic="system")
add("Anon_Inderscience_Hybrid", "NOT-VERIFIED", "misc", dict(
    title="A Hybrid Machine Learning and Deep Learning Framework for High-Accuracy Phishing Email Detection", author="(anonymous draft)", year="n.d."),
    dataset="enron spam data.csv", n="33,107", arch="NB, LR, SGD, XGBoost, DT, RF, MLP, LSTM, BiLSTM, GRU",
    protocol="stratified 80/20", metrics="LSTM accuracy 99.9%", limitations="anonymous template draft -> not cited; spam not phishing; random split",
    topic="deep learning")
add("Ibrahim2026", "VERIFIED-PDF", "article", dict(
    title="Phishing Email Detection Using {BERT} and {RoBERTa}", author="Ibrahim, Mariam and Elhafiz, Ruba", journal="Computation",
    year="2026", volume="14", number="2", pages="46", doi="10.3390/computation14020046"),
    dataset="Nazario (phishing) + Enron (ham), balanced", arch="fine-tuned BERT, RoBERTa", protocol="single split",
    metrics="accuracy, precision, recall, F1", findings="RoBERTa fewer false negatives than BERT",
    limitations="source-label confound (Nazario vs Enron); no cross-corpus test", topic="transformers")
add("Shaukat2026", "PARTIAL", "article", dict(
    title="Phishing Email Detection With Machine Learning Algorithms", author="Shaukat, Aalia and Javed, Tayyaba and Nazir, Saquib",
    journal="Annual Methodological Archive Research Review", year="2026", volume="4", number="4", doi="",
    note="ISSN 3007-3197; journal title from the publisher site header, verify"),
    dataset="public 'Phishing Email Dataset'", arch="NB, LR, DT, RF on TF-IDF", protocol="70/30 split",
    metrics=">98% accuracy (RF, LR)", limitations="single random split; no dedup", topic="classical ML")

# ---------------------------------------------------------------- author-specified references (Crossref-checked)
add("Khayati2026ADAPTPHISH", "VERIFIED-WEB", "article", dict(
    title="{ADAPT-PHISH}: Leakage-Audited Cross-Corpus Evaluation of Phishing {URL} Detectors and a Negative Result on Evidence-Gated Adaptation",
    author="Khayati, Mohamed and Bourigue, Rachid and Ait Omar, Driss and Baslam, Mohamed", journal="IEEE Access", year="2026",
    doi="10.1109/ACCESS.2026.3756543", note="early access"),
    dataset="phishing URL corpora", arch="URL detectors + evidence-gated adaptation", protocol="leakage-audited cross-corpus",
    findings="negative result for evidence-gated adaptation", open_q="extend leakage-audited evaluation to e-mail content", topic="prior work (authors)")
add("Bourigue2025Smishing", "VERIFIED-WEB", "article", dict(
    title="Combating modern smishing: A deep learning framework leveraging hybrid {CNN-LSTM} and attention mechanisms",
    author="Bourigue, Rachid and Ait Omar, Driss and Khayati, Mohamed and Zougagh, Hicham",
    journal="International Journal of Information Technology", year="2025", doi="10.1007/s41870-025-03013-x"),
    dataset="UCI SMS Spam Collection (+SMOTE)", arch="CNN-LSTM + multi-head attention, Bayesian HPO",
    metrics="acc 99.17%, AUC 0.9996", limitations="single dataset; oversampling", topic="prior work (authors)")
add("LuLiuMeng2026PhishingEdge", "VERIFIED-WEB", "incollection", dict(
    title="Mitigating Phishing Attacks Through Multi-layer Edge Task Offloading For Cyber-Physical Systems",
    author="Lu, Fang and Liu, Fan and Meng, Weizhi", booktitle="Mobile and Ubiquitous Systems: Computing, Networking and Services (MobiQuitous 2025)",
    series="Lecture Notes of the Institute for Computer Sciences, Social Informatics and Telecommunications Engineering",
    volume="684", pages="208--226", year="2026", publisher="Springer Nature Switzerland", doi="10.1007/978-3-032-22503-0_12"),
    arch="edge task offloading for phishing mitigation in CPS", topic="deployment / efficiency")
add("Sui2025EPAD", "VERIFIED-WEB", "article", dict(
    title="{EPAD}: Ethereum phishing scam detection via graph contrastive learning",
    author="Sui, Hao and Zhang, Jiale and Chen, Bing and Wu, Di and Sun, Xiaobing and Palaiahnakote, Shivakumara",
    journal="Expert Systems with Applications", year="2025", volume="288", pages="128227", doi="10.1016/j.eswa.2025.128227"),
    arch="graph contrastive learning", topic="graph learning for phishing")
add("Li2022SupervisedEmailIoT", "VERIFIED-WEB", "article", dict(
    title="An empirical study of supervised email classification in {Internet of Things}: Practical performance and key influencing factors",
    author="Li, Wenjuan and Ke, Lishan and Meng, Weizhi and Han, Jinguang", journal="International Journal of Intelligent Systems",
    year="2022", volume="37", number="1", pages="287--304", doi="10.1002/int.22625"),
    dataset="three real environments, >900 users", arch="supervised classifiers (LibSVM, SMO-SVM, ...)",
    findings="performance fluctuates with datasets; user feedback matters", topic="email classification (practical)")
add("Li2019MultiViewEmailIoT", "VERIFIED-WEB", "article", dict(
    title="Design of multi-view based email classification for {IoT} systems via semi-supervised learning",
    author="Li, Wenjuan and Meng, Weizhi and Tan, Zhiyuan and Xiang, Yang", journal="Journal of Network and Computer Applications",
    year="2019", volume="128", pages="56--63", doi="10.1016/j.jnca.2018.12.002"),
    arch="multi-view disagreement-based semi-supervised learning", findings="multi-view beats single view", topic="multi-view email classification")
add("LiMeng2015ICC", "VERIFIED-WEB", "inproceedings", dict(
    title="An empirical study on email classification using supervised machine learning in real environments",
    author="Li, Wenjuan and Meng, Weizhi", booktitle="Proc. IEEE International Conference on Communications (ICC)", year="2015",
    pages="7438--7443", doi=""), topic="email classification (practical)")

# ---------------------------------------------------------------- datasets
add("Champa2023Zenodo", "VERIFIED-WEB", "misc", dict(
    title="Phishing Email Curated Datasets", author="Champa, Arifa Islam", year="2023", howpublished="Zenodo, v1, CC BY 4.0",
    doi="10.5281/zenodo.8339691"), dataset="11 CSV files (CEAS_08, Enron, Ling, Nazario, Nazario_5, Nigerian_5, Nigerian_Fraud, SpamAssasin, TREC_05/06/07)",
    n="449.3 MB", topic="dataset")
add("Champa2024ISDFS", "VERIFIED-WEB", "inproceedings", dict(
    title="Why Phishing Emails Escape Detection: A Closer Look at the Failure Points", author="Champa, Arifa I. and Rabbi, Md Fazle and Zibran, Minhaz F.",
    booktitle="Proc. 12th International Symposium on Digital Forensics and Security (ISDFS)", year="2024", pages="1--6",
    doi="10.1109/ISDFS60797.2024.10527344"), dataset="11 curated datasets", n="217,470", arch="five ML algorithms + error analysis",
    findings="identifies patterns of misclassified e-mails", topic="dataset / failure analysis")
add("Champa2024ICMI", "VERIFIED-WEB", "inproceedings", dict(
    title="Curated Datasets and Feature Analysis for Phishing Email Detection with Machine Learning",
    author="Champa, Arifa I. and Rabbi, Md Fazle and Zibran, Minhaz F.",
    booktitle="Proc. 3rd IEEE International Conference on Computing and Machine Intelligence (ICMI)", year="2024", pages="1--7",
    doi="10.1109/ICMI60790.2024.10585821"), dataset="7 curated datasets", n="203,176", arch="five ML algorithms + feature analysis", topic="dataset")
add("it4lia2025HF", "PARTIAL", "misc", dict(
    title="PhishingEmailCuratedDatasets\\_Cleaned", author="{IT4LIA AI Factory}", year="n.d.",
    howpublished="Hugging Face dataset it4lia/PhishingEmailCuratedDatasets\\_Cleaned (derived from Zenodo 8339691), CC BY 4.0",
    url="https://huggingface.co/datasets/it4lia/PhishingEmailCuratedDatasets_Cleaned"),
    n="181,907 rows after removing 35,297 duplicates; 53 numeric features", topic="dataset (derived)")
add("Greco2024", "VERIFIED-WEB", "inproceedings", dict(
    title="David versus Goliath: Can Machine Learning Detect {LLM}-Generated Text? A Case Study in the Detection of Phishing Emails",
    author="Greco, Francesco and Desolda, Giuseppe and Esposito, Andrea and Carelli, Alessandro",
    booktitle="Proc. Italian Conference on CyberSecurity (ITASEC 2024), CEUR Workshop Proceedings Vol. 3731", year="2024",
    url="https://ceur-ws.org/Vol-3731/paper41.pdf"),
    dataset="1,000 human phishing (most recent of Zenodo Nazario + Nigerian Fraud) + 1,000 WormGPT-generated phishing; Kaggle release",
    findings="classical ML can separate LLM-generated from human phishing", limitations="human part re-uses the Zenodo corpora -> overlap with our development pool",
    topic="dataset (external, LLM)")
add("Greco2024Kaggle", "PARTIAL", "misc", dict(
    title="Human-{LLM} generated phishing-legitimate emails", author="Greco, Francesco", year="2024",
    howpublished="Kaggle dataset francescogreco97/human-llm-generated-phishing-legitimate-emails",
    url="https://www.kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails", note="licence to verify on Kaggle"),
    topic="dataset (external, LLM)")
add("BustioMartinez2026SpaPhish", "VERIFIED-WEB", "misc", dict(
    title="{SpaPhish}: A {Spanish} Dataset for Phishing and Psychological Pattern Detection",
    author="Bustio-Mart{\\'i}nez, L{\\'a}zaro and Fuentes-Fuentes, Viviana and Agudelo-Fuentes, Luisa Fernanda and Herrera-Semenets, Vitali and Llanes-Guilarte, Darian and Trujillo-Fern{\\'a}ndez, Felipe Antonio and Carde{\\~n}a-Matamoros, Carlos Antonio and Betancourt-Moreno, Carlos Francisco and Haase-Hern{\\'a}ndez, Joshua Ismael and Molano-Jim{\\'e}nez, Andr{\\'e}s Guillermo and van den Berg, Jan",
    year="2026", howpublished="Mendeley Data, V5, CC BY 4.0", doi="10.17632/hz2d6gz7pc.5"),
    dataset="1,395 Spanish e-mails (731 phishing, 664 legitimate), 47 variables, persuasion annotations", topic="dataset (external, multilingual)")
add("HF_jmmrcp_IBM", "PARTIAL", "misc", dict(
    title="phishing-{IBM}", author="{jmmrcp}", year="n.d.", howpublished="Hugging Face dataset jmmrcp/phishing-IBM",
    doi="10.57967/hf/2983", note="licence and provenance not stated on the card"),
    n="16,672 (train 15k / test 1.67k)", topic="dataset (external, unknown provenance)")
add("WangManning2012", "VERIFIED", "inproceedings", dict(
    title="Baselines and Bigrams: Simple, Good Sentiment and Topic Classification", author="Wang, Sida and Manning, Christopher",
    booktitle="Proceedings of the 50th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)",
    year="2012", pages="90--94", publisher="Association for Computational Linguistics", url="https://aclanthology.org/P12-2018/"),
    arch="NB-SVM (NB log-count-ratio features + linear model)", topic="text classification")
add("PhishingPot", "VERIFIED", "misc", dict(
    title="Phishing Pot: a collection of real phishing samples collected via honey pots", author="{rf-peixoto}", year="2026",
    howpublished="GitHub repository rf-peixoto/phishing\\_pot", url="https://github.com/rf-peixoto/phishing_pot",
    note="licence CC BY-NC 4.0; accessed 4 December 2026"),
    n="12,864 .eml files", topic="dataset (real phishing, 2021-2026)")
add("ApachePonyMail", "VERIFIED", "misc", dict(
    title="Apache Pony Mail: public mailing-list archives of the Apache Software Foundation", author="{Apache Software Foundation}",
    year="2026", howpublished="mbox archive API", url="https://lists.apache.org", note="accessed December 2026"),
    n="public mailing lists", topic="dataset (modern legitimate e-mail)")
add("Reimers2019SBERT", "STANDARD-RECORD", "inproceedings", dict(
    title="Sentence-{BERT}: Sentence Embeddings using {S}iamese {BERT}-Networks", author="Reimers, Nils and Gurevych, Iryna",
    booktitle="Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)",
    year="2019", pages="3982--3992", doi="10.18653/v1/D19-1410"),
    n="-", topic="sentence embeddings")
add("Wang2020MiniLM", "STANDARD-RECORD", "inproceedings", dict(
    title="{MiniLM}: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers",
    author="Wang, Wenhui and Wei, Furu and Dong, Li and Bao, Hangbo and Yang, Nan and Zhou, Ming",
    booktitle="Advances in Neural Information Processing Systems (NeurIPS)", year="2020"),
    n="-", topic="compact transformer encoder")
add("Toth2026PhishFuzzer", "VERIFIED", "inproceedings", dict(
    title="The Phish, The Spam, and The Valid: Generating Feature-Rich Emails for Benchmarking {LLMs}",
    author="Toth, Rebeka and Gruschka, Nils and Bisztray, Tamas",
    booktitle="CYBERSEC 2026: The First International Conference on Security and Cybersecurity in the AI and Digital Context",
    year="2026", note="accepted, forthcoming; dataset at https://github.com/DataPhish/PhishFuzzer (CC BY-NC 4.0); arXiv:2511.21448",
    url="https://github.com/DataPhish/PhishFuzzer"),
    n="3,300 human seeds + 19,800 LLM variants", topic="dataset (phishing/spam/valid, LLM-generated)")
add("HF_puyang_seven", "PARTIAL", "misc", dict(
    title="seven-phishing-email-datasets", author="{puyang2025}", year="n.d.",
    howpublished="Hugging Face dataset puyang2025/seven-phishing-email-datasets", note="licence: other; aggregates the same seven public corpora"),
    n="203,017", topic="dataset (derived mirror)")
add("HF_drorrabin", "PARTIAL", "misc", dict(
    title="phishing\\_emails-data", author="{drorrabin}", year="n.d.",
    howpublished="Hugging Face dataset drorrabin/phishing\\_emails-data (from Kaggle subhajournal/phishingemails)", note="licence not stated"),
    n="30,651 (train 26.9k / test 3.71k)", topic="dataset (external, complementary)")
add("AlSubaiey2024", "PARTIAL", "article", dict(
    title="Novel interpretable and robust web-based {AI} platform for phishing email detection",
    author="Al-Subaiey, Abdulla and Al-Thani, Mohammed and Alam, Naser Abdullah and Antora, Kaniz Fatema and Khandakar, Amith and Zaman, SM Ashfaq Uz",
    journal="Computers and Electrical Engineering", year="2024", doi="10.1016/j.compeleceng.2024.109625", note="volume/pages to verify"),
    dataset="merged public corpora (~82,500 e-mails, exact-text dedup)", metrics="F1 0.99", arch="ML + XAI web platform", topic="dataset / system")
add("Mendes2025MeAJOR", "PARTIAL", "misc", dict(
    title="{MeAJOR} Corpus: A Multi-Source Dataset for Phishing Email Detection", author="Mendes, Paulo and others",
    year="2025", howpublished="arXiv preprint arXiv:2507.17978", note="preprint; full author list to verify"),
    arch="RF, XGB, MLP, CNN over feature configurations", topic="dataset")

# ---------------------------------------------------------------- closest competitors / recent work
add("Bhuiyan2026Fragility", "VERIFIED-WEB", "article", dict(
    title="The Fragility of Phishing Detection Models: Evidence from Cross-Corpus Transfer, Prevalence Shift, Artifact Learning, and Evasion Risk",
    author="Bhuiyan, Istiaque and Bhuiyan, Tanvir", journal="Big Data and Cognitive Computing", year="2026", volume="10", number="7",
    pages="211", doi="10.3390/bdcc10070211"),
    dataset="CEAS_08, Enron, Ling, Nazario, Nigerian Fraud, SpamAssassin (Kaggle compilation, ~82,486)",
    arch="TF-IDF + LR / Linear SVC", protocol="single-corpus transfer, LOCO, dataset identification, prevalence sweep, rule-based evasion",
    metrics="F1, paired bootstrap, McNemar, ECE", findings="dataset identity ~0.97-0.98 accuracy; LOCO F1 0.76-0.90; recall collapses at 1% prevalence",
    limitations="diagnostic only (no invariance method); two linear models; 1,000-character cap; near-duplicate audit not reported",
    open_q="a method that reduces artefact reliance under LOCO; campaign-level leakage control", topic="CLOSEST COMPETITOR")
add("LopezMamani2026Spanish", "VERIFIED-WEB", "article", dict(
    title="Cross-Dataset Reliability Evaluation of {Spanish} Phishing-Email Detectors Under Distribution Shift",
    author="Lopez Mamani, Leidy Madu and Ibarra-Cabrera, Manuel J.", journal="Journal of Cybersecurity and Privacy", year="2026",
    volume="6", number="6", pages="213", doi="10.3390/jcp6060213"),
    dataset="SpaPhish (1,395), SpearPhishMX (3,004)", arch="TF-IDF LR/SVM, BETO, BERTIN, LoRA", protocol="zero-shot + 0-20% target labels, 3-5 seeds",
    findings="zero-shot F1 0.38-0.46; ranking inversion; 10% labels recover most gain; plasticity-retention trade-off",
    limitations="two Spanish corpora; corpora remain distinguishable", topic="cross-corpus adaptation")
add("Pajola2025EPhishGen", "PARTIAL", "inproceedings", dict(
    title="{E-PhishGen}: Unlocking Novel Research in Phishing Email Detection",
    author="Pajola, Luca and Caripoti, Eugenio and Banzer, Stefan and Pizzi, Simeone and Conti, Mauro and Apruzzese, Giovanni",
    booktitle="ACM conference proceedings (2025)", year="2025", doi="10.1145/3733799.3762967", note="arXiv:2509.01791; proceedings title to verify"),
    dataset="E-PhishLLM (16,616 LLM-generated e-mails, 3 languages)", findings="all models show poor cross-dataset generalisation", topic="LLM phishing")
add("Heiding2024", "VERIFIED-WEB", "article", dict(
    title="Devising and Detecting Phishing Emails Using Large Language Models",
    author="Heiding, Fredrik and Schneier, Bruce and Vishwanath, Arun and Bernstein, Jeremy and Park, Peter S.",
    journal="IEEE Access", year="2024", volume="12", pages="42131--42146", doi="10.1109/ACCESS.2024.3375882"),
    n="112 participants", arch="GPT-4 / V-Triad generation; LLM-based detection", topic="LLM phishing")
add("Gholampour2023", "PARTIAL", "inproceedings", dict(
    title="Adversarial Robustness of Phishing Email Detection Models", author="Gholampour, Parisa Mehdi and Verma, Rakesh M.",
    booktitle="Proc. 9th ACM International Workshop on Security and Privacy Analytics (IWSPA@CODASPY)", year="2023", pages="67--76", doi="",
    note="DOI to verify"), topic="adversarial robustness")
add("Bobe2026", "PARTIAL", "misc", dict(
    title="Diagnosing Generalization Failures in Fine-Tuned {LLMs}: A Cross-Architectural Study on Phishing Detection",
    author="Bobe, Frank and Vetaw, Gregory D. and Pavlick, Chase and Bryner, Darshan and Cook, Matthew and Salas-Vernis, Jose",
    year="2026", howpublished="arXiv preprint arXiv:2601.10524"), arch="fine-tuned Llama 3.1 8B / Gemma 2 9B / Mistral + SHAP",
    findings="generalisation depends on architecture x data diversity", topic="LLM generalisation (preprint)")
add("Toth2025", "PARTIAL", "misc", dict(
    title="Constructing and Benchmarking: a Labeled Email Dataset for Text-Based Phishing and Spam Detection Framework",
    author="Toth, Rebeka and Bisztray, Tamas and Dubniczky, Richard A.", year="2025", howpublished="arXiv preprint arXiv:2511.21448"),
    dataset="phishing/spam/legitimate, human vs LLM-generated", topic="LLM phishing dataset (preprint)")
add("Bountakas2023HELPHED", "PARTIAL", "article", dict(
    title="{HELPHED}: Hybrid Ensemble Learning {PHishing} Email Detection", author="Bountakas, Panagiotis and Xenakis, Christos",
    journal="Journal of Network and Computer Applications", year="2023", volume="210", pages="103545", doi="", note="DOI to verify"),
    arch="stacking / soft voting over hybrid content+text features", metrics="F1 0.9942", topic="ensemble")
add("Connolly2025", "VERIFIED-WEB", "article", dict(
    title="Effective ensemble learning phishing detection system using hybrid feature selection", author="Connolly, Aaron and Atlam, Hany F.",
    journal="Journal of Network and Computer Applications", year="2025", volume="242", pages="104251", doi="10.1016/j.jnca.2025.104251"),
    arch="stacking with hybrid feature selection (header, body, URL)", topic="ensemble / multiview")

# ---------------------------------------------------------------- methodology (invariance, leakage, uncertainty, drift, stats)
add("Arp2022", "VERIFIED-WEB", "inproceedings", dict(
    title="Dos and Don'ts of Machine Learning in Computer Security",
    author="Arp, Daniel and Quiring, Erwin and Pendlebury, Feargus and Warnecke, Alexander and Pierazzi, Fabio and Wressnegger, Christian and Cavallaro, Lorenzo and Rieck, Konrad",
    booktitle="Proc. 31st USENIX Security Symposium", year="2022", publisher="USENIX Association"), topic="evaluation pitfalls")
add("Kapoor2023", "VERIFIED-WEB", "article", dict(
    title="Leakage and the reproducibility crisis in machine-learning-based science", author="Kapoor, Sayash and Narayanan, Arvind",
    journal="Patterns", year="2023", volume="4", number="9", pages="100804", doi="10.1016/j.patter.2023.100804"), topic="leakage")
add("LiYa2018CIDDG", "VERIFIED-WEB", "inproceedings", dict(
    title="Deep Domain Generalization via Conditional Invariant Adversarial Networks",
    author="Li, Ya and Tian, Xinmei and Gong, Mingming and Liu, Yajing and Liu, Tongliang and Zhang, Kun and Tao, Dacheng",
    booktitle="Proc. European Conference on Computer Vision (ECCV)", year="2018", pages="624--639", doi="10.1007/978-3-030-01267-0_38"),
    topic="conditional invariance")
add("Zhao2019", "VERIFIED-WEB", "inproceedings", dict(
    title="On Learning Invariant Representations for Domain Adaptation", author="Zhao, Han and Tachet des Combes, Remi and Zhang, Kun and Gordon, Geoffrey",
    booktitle="Proc. 36th International Conference on Machine Learning (ICML), PMLR 97", year="2019", pages="7523--7532"),
    findings="marginal invariance provably hurts under label-distribution shift", topic="invariance theory")
add("Ganin2016", "STANDARD-RECORD", "article", dict(
    title="Domain-Adversarial Training of Neural Networks", author="Ganin, Yaroslav and Ustinova, Evgeniya and Ajakan, Hana and Germain, Pascal and Larochelle, Hugo and Laviolette, Fran{\\c{c}}ois and Marchand, Mario and Lempitsky, Victor",
    journal="Journal of Machine Learning Research", year="2016", volume="17", number="59", pages="1--35"), topic="adversarial invariance")
add("Elazar2018", "STANDARD-RECORD", "inproceedings", dict(
    title="Adversarial Removal of Demographic Attributes from Text Data", author="Elazar, Yanai and Goldberg, Yoav",
    booktitle="Proc. Conference on Empirical Methods in Natural Language Processing (EMNLP)", year="2018", pages="11--21",
    doi="10.18653/v1/D18-1002"), findings="adversarially trained encoders still leak the protected attribute to post-hoc probes",
    topic="limits of adversarial removal")
add("Arjovsky2019", "STANDARD-RECORD", "misc", dict(
    title="Invariant Risk Minimization", author="Arjovsky, Martin and Bottou, L{\\'e}on and Gulrajani, Ishaan and Lopez-Paz, David",
    year="2019", howpublished="arXiv preprint arXiv:1907.02893"), topic="invariance")
add("Guo2017", "STANDARD-RECORD", "inproceedings", dict(
    title="On Calibration of Modern Neural Networks", author="Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.",
    booktitle="Proc. 34th International Conference on Machine Learning (ICML), PMLR 70", year="2017", pages="1321--1330"), topic="calibration")
add("Geifman2017", "STANDARD-RECORD", "inproceedings", dict(
    title="Selective Classification for Deep Neural Networks", author="Geifman, Yonatan and El-Yaniv, Ran",
    booktitle="Advances in Neural Information Processing Systems 30 (NeurIPS)", year="2017"), topic="selective classification")
add("Lakshminarayanan2017", "STANDARD-RECORD", "inproceedings", dict(
    title="Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles",
    author="Lakshminarayanan, Balaji and Pritzel, Alexander and Blundell, Charles",
    booktitle="Advances in Neural Information Processing Systems 30 (NeurIPS)", year="2017"), topic="uncertainty")
add("Ovadia2019", "STANDARD-RECORD", "inproceedings", dict(
    title="Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift",
    author="Ovadia, Yaniv and Fertig, Emily and Ren, Jie and Nado, Zachary and Sculley, D. and Nowozin, Sebastian and Dillon, Joshua V. and Lakshminarayanan, Balaji and Snoek, Jasper",
    booktitle="Advances in Neural Information Processing Systems 32 (NeurIPS)", year="2019"), topic="uncertainty under shift")
add("Saerens2002", "STANDARD-RECORD", "article", dict(
    title="Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure",
    author="Saerens, Marco and Latinne, Patrice and Decaestecker, Christine", journal="Neural Computation", year="2002",
    volume="14", number="1", pages="21--41", doi="10.1162/089976602753284446"), topic="prior shift")
add("Gama2014", "STANDARD-RECORD", "article", dict(
    title="A Survey on Concept Drift Adaptation", author="Gama, Jo{\\~a}o and {\\v{Z}}liobait{\\.e}, Indr{\\.e} and Bifet, Albert and Pechenizkiy, Mykola and Bouchachia, Abdelhamid",
    journal="ACM Computing Surveys", year="2014", volume="46", number="4", pages="44:1--44:37", doi="10.1145/2523813"), topic="drift")
add("Pendlebury2019", "STANDARD-RECORD", "inproceedings", dict(
    title="{TESSERACT}: Eliminating Experimental Bias in Malware Classification across Space and Time",
    author="Pendlebury, Feargus and Pierazzi, Fabio and Jordaney, Roberto and Kinder, Johannes and Cavallaro, Lorenzo",
    booktitle="Proc. 28th USENIX Security Symposium", year="2019", pages="729--746"), topic="temporal bias")
add("QuioneroCandela2009", "STANDARD-RECORD", "book", dict(
    title="Dataset Shift in Machine Learning", author="Qui{\\~n}onero-Candela, Joaquin and Sugiyama, Masashi and Schwaighofer, Anton and Lawrence, Neil D.",
    publisher="MIT Press", year="2009"), topic="dataset shift")
add("Broder1997", "STANDARD-RECORD", "inproceedings", dict(
    title="On the resemblance and containment of documents", author="Broder, Andrei Z.",
    booktitle="Proc. Compression and Complexity of SEQUENCES 1997", year="1997", pages="21--29", doi="10.1109/SEQUEN.1997.666900"), topic="near-duplicate detection")
add("Lee2022Dedup", "STANDARD-RECORD", "inproceedings", dict(
    title="Deduplicating Training Data Makes Language Models Better",
    author="Lee, Katherine and Ippolito, Daphne and Nystrom, Andrew and Zhang, Chiyuan and Eck, Douglas and Callison-Burch, Chris and Carlini, Nicholas",
    booktitle="Proc. 60th Annual Meeting of the Association for Computational Linguistics (ACL)", year="2022", pages="8424--8445",
    doi="10.18653/v1/2022.acl-long.577"), topic="deduplication")
add("Klimt2004", "STANDARD-RECORD", "inproceedings", dict(
    title="The {Enron} Corpus: A New Dataset for Email Classification Research", author="Klimt, Bryan and Yang, Yiming",
    booktitle="Machine Learning: ECML 2004, LNCS 3201", year="2004", pages="217--226", doi="10.1007/978-3-540-30115-8_22"), topic="dataset")
add("Devlin2019", "STANDARD-RECORD", "inproceedings", dict(
    title="{BERT}: Pre-training of Deep Bidirectional Transformers for Language Understanding",
    author="Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina", booktitle="Proc. NAACL-HLT", year="2019",
    pages="4171--4186", doi="10.18653/v1/N19-1423"), topic="transformers")
add("Liu2019RoBERTa", "STANDARD-RECORD", "misc", dict(
    title="{RoBERTa}: A Robustly Optimized {BERT} Pretraining Approach", author="Liu, Yinhan and Ott, Myle and Goyal, Naman and Du, Jingfei and Joshi, Mandar and Chen, Danqi and Levy, Omer and Lewis, Mike and Zettlemoyer, Luke and Stoyanov, Veselin",
    year="2019", howpublished="arXiv preprint arXiv:1907.11692"), topic="transformers")
add("Sanh2019", "STANDARD-RECORD", "misc", dict(
    title="{DistilBERT}, a distilled version of {BERT}: smaller, faster, cheaper and lighter",
    author="Sanh, Victor and Debut, Lysandre and Chaumond, Julien and Wolf, Thomas", year="2019", howpublished="arXiv preprint arXiv:1910.01108"),
    topic="transformers")
add("Demsar2006", "STANDARD-RECORD", "article", dict(
    title="Statistical Comparisons of Classifiers over Multiple Data Sets", author="Dem{\\v{s}}ar, Janez",
    journal="Journal of Machine Learning Research", year="2006", volume="7", pages="1--30"), topic="statistics")
add("Dietterich1998", "STANDARD-RECORD", "article", dict(
    title="Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms", author="Dietterich, Thomas G.",
    journal="Neural Computation", year="1998", volume="10", number="7", pages="1895--1923", doi="10.1162/089976698300017197"), topic="statistics")
add("Holm1979", "STANDARD-RECORD", "article", dict(
    title="A Simple Sequentially Rejective Multiple Test Procedure", author="Holm, Sture",
    journal="Scandinavian Journal of Statistics", year="1979", volume="6", number="2", pages="65--70"), topic="statistics")


# ---------------------------------------------------------------- novelty matrix (Section 2 of the master prompt)
NOVELTY = [
    {"component": "A. Provenance Graph Intelligence (PGI)",
     "closest_work": "EvoMail heterogeneous e-mail graph (arXiv 2509.21129, preprint); EPAD graph contrastive (Sui2025EPAD, Ethereum); Li2019MultiViewEmailIoT",
     "difference": "graph used as leakage-controlled, inductive evidence with out-of-fold label flow and provenance-only source/period nodes; no LLM agent",
     "mechanism": "g(x) = [kNN rate, domain rate (Beta prior), template/campaign support on TRAIN pool]; rules R1-R4",
     "hypothesis": "H_A: adding graph evidence improves LOCO F1 over the text expert without raising source predictability",
     "ablation": "w/o PGI; graph-only; text+graph", "criterion": "paired-bootstrap ΔF1 CI > 0 on >= half of LOCO folds; Holm-adjusted",
     "status": "combination of known ideas; novelty = leakage-safe inductive formulation for e-mail corpora"},
    {"component": "B. Counterfactual Artifact Disentanglement (CAD)",
     "closest_work": "DANN (Ganin2016); CIDDG (LiYa2018CIDDG); Zhao2019 trade-off; Bhuiyan2026Fragility diagnoses dataset identity but proposes no method",
     "difference": "class-conditional source adversary motivated by the measured source-label confound (single-class corpora), plus a separate nuisance space and MP-consistency",
     "mechanism": "min_E max_{A_c} L_task - λ Σ_c CE(q_c(s|Z_e), s | y=c) + λ_n CE(r(s|Z_n)) + λ_o ||Z_e^T Z_n||² + λ_cec ||f(x)-f(T(x))||²",
     "hypothesis": "H_B: conditional adversary lowers within-class source probe accuracy AND improves LOCO F1 vs marginal adversary and vs none",
     "ablation": "adv = none | marginal | conditional", "criterion": "within-class source-probe bAcc ↓ and LOCO F1 ↑ (both CI-supported)",
     "status": "conditional invariance is established (CIDDG); applying it to the phishing source-label confound is the contribution; no causal identification claimed"},
    {"component": "C. Cross-Corpus Evidence Consistency (CEC)",
     "closest_work": "rule-based artefact transformations (Bhuiyan2026Fragility); DeepWordBug-style attacks (arXiv 2509.20589)",
     "difference": "three-family protocol (MP must not change, EV must not change, SEM must change in a stated direction) with train/test transform families disjoint",
     "mechanism": "flip rate and |Δp| on MP/EV; directional agreement on SEM; MP-consistency loss in training",
     "hypothesis": "H_C: CEC lowers EV flip rate without lowering SEM directional agreement",
     "ablation": "w/o CEC (λ_cec = 0)", "criterion": "EV recall retention ↑ with SEM agreement not ↓ (CI)", "status": "new evaluation protocol + regulariser"},
    {"component": "D. Reliability-Gated Evidence Fusion (RGEF)",
     "closest_work": "stacking/soft voting (Bountakas2023HELPHED, Connolly2025); multi-view (Li2019MultiViewEmailIoT)",
     "difference": "per-sample gate conditioned on availability, entropy, disagreement and OOD; masked for missing modalities",
     "mechanism": "g_v = softmax(u_v^T r_v + c_v); p = σ(α Σ g_v l_v + β)",
     "hypothesis": "H_D: reliability gate > fixed/late/early fusion under LOCO", "ablation": "early | late | fixed | availability | reliability",
     "criterion": "ΔF1 and Δlog-loss CI > 0 vs best fixed fusion", "status": "gating is known; the reliability features and missing-modality masking for e-mail corpora are the contribution"},
    {"component": "E. Uncertainty-Aware Selective Detection (UASD)",
     "closest_work": "Geifman2017; Guo2017; Ovadia2019; not used in the phishing-email papers reviewed here",
     "difference": "abstention driven by expert disagreement + OOD + entropy, threshold fixed on validation, evaluated cross-corpus",
     "mechanism": "U = mean rank(entropy, disagreement, OOD); abstain if U > τ (val risk <= target)",
     "hypothesis": "H_E: at matched coverage UASD lowers FPR vs confidence-only abstention", "ablation": "w/o UASD; entropy-only",
     "criterion": "AURC ↓; selective FPR ↓ at coverage 0.9", "status": "application + evaluation under LOCO; no guarantee claimed"},
    {"component": "F. Drift-Aware Controlled Adaptation (DACA)",
     "closest_work": "ADAPT-PHISH negative result (Khayati2026ADAPTPHISH); LopezMamani2026Spanish (LoRA plasticity/retention); Saerens2002",
     "difference": "adaptation with an explicit three-condition safety gate; rejection is a logged outcome",
     "mechanism": "Platt proposal on half of the target labels; accept iff n >= n_min, bootstrap lower bound of log-loss gain > 0, source FPR increase <= δ",
     "hypothesis": "H_F: gated adaptation never increases source FPR beyond δ and improves target log-loss when accepted",
     "ablation": "none | threshold-only | naive | controlled | rejected", "criterion": "source ΔFPR <= δ in 100% of accepted cases",
     "status": "safety-gated adaptation; honest reporting of rejections"},
    {"component": "G. Campaign-family-aware leakage prevention",
     "closest_work": "exact-text dedup (AlSubaiey2024; it4lia HF release); dataset identification (Bhuiyan2026Fragility); Lee2022Dedup",
     "difference": "6-level audit incl. MinHash-LSH near duplicates, label-free campaign families (templates + rare domains) and cross-corpus contamination matrix used to build group splits and purge LOCO training sets",
     "mechanism": "union-find over Jaccard >= 0.5 links and shared rare registered domains", "hypothesis": "H_G (RQ1): naive random splits inflate F1/AUC relative to campaign-grouped splits",
     "ablation": "naive random vs grouped vs grouped+purged", "criterion": "inflation Δ with CI", "status": "new for phishing-email corpora (to our knowledge; re-check before submission)"},
    {"component": "H. Evidence stability under controlled transformations",
     "closest_work": "see C", "difference": "stability measured per expert and for the fused model", "mechanism": "per-expert flip rates",
     "hypothesis": "H_H: the gate shifts weight away from unstable experts under EV", "ablation": "gate weights clean vs EV",
     "criterion": "Δ gate weight of unstable expert < 0", "status": "analysis"},
]
