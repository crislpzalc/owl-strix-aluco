# Concept list

Plain descriptions of what can be seen in the tissue, used to describe the tissue types our model
finds. The final names of the 16 tissue types, given by reviewers with medical training, are in `tissue_types_313d82d8.csv`.

Never add terms that belong to grading or staging systems, or that describe a known biomarker:

- Gleason pattern / grade, Grade Group, ISUP
- cribriform, fused glands, poorly formed glands, single cells / cords, solid sheets, small crowded glands (Gleason pattern descriptors)
- comedonecrosis, intraductal carcinoma
- perineural invasion, lymphovascular invasion, extraprostatic extension, positive margin, pT stage

Nerves, vessels and fat can be described as tissue (O02, O03, O01), but never as "invasion".
