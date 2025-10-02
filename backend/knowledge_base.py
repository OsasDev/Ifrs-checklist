# app/models/knowledge_base.py
# app/models/knowledge_base.py

CHECKLIST_ITEMS = {
    "IFRS 16": [
        "Verify that the discount rate used (implicit rate or lessee's incremental borrowing rate) is disclosed and applied correctly to the lease liability.",
        "Check that the amortization method and period for the right-of-use asset is consistent with the lease term and is disclosed.",
        "Confirm the lease term includes the non-cancellable period and any periods covered by an option to extend if reasonably certain.",
        "Verify that variable lease payments not included in the lease liability are erate when there is a change in lease term or payments.",
        "Confirm that reductions in lease liability from modifications are recognized as adjustments to the right-of-use asset, not directly in P&L.",
        "Verify that modifications adding additional assets are assessed as separate leases when the consideration increases by the standalone price.",
        "Check that each modification is assessed individually to determine the appropriate accounting treatment.",
        "Confirm that modifications changing only payments may use the original discount rate if other terms are unchanged.",
        "Check that modifications involving changes to lease term or residual guarantees typically require revised discount rates.",
        "Verify that lease modifications are accounted for prospectively from the modification date.",
        "Check that modification accounting follows the specific guidance in IFRS 16 rather than a one-size-fits-all policy.",
        "Confirm that lease term reductions are accounted for as partial terminations with proportionate adjustment to the right-of-use asset.",
        "Check that material lease modifications are appropriately disclosed regardless of quantitative materiality thresholds.",
        "Verify that lease modifications can result in reclassification if the modification changes the lease terms substantially.",
        "Check that lease modifications require reassessment of lease classification, lease term, and discount rate as appropriate.",
        "Confirm that lease modification adjustments are recognized in profit or loss through the right-of-use asset adjustment.",
        "Check that modifications to variable lease payments are accounted for when the modification occurs, not when payments are made.",
        "Verify that modifications adding options require reassessment of lease term based on reasonable certainty of exercise.",
        "Check that right-of-use assets are tested for impairment when indicators exist, which may coincide with modifications.",
        "Confirm that the discount rate for modifications should reflect the interest rate implicit in the lease if readily determinable, otherwise the lessee's incremental borrowing rate.",
        "Check that lease modifications are accounted for at the effective date of the modification, which may differ from the signing date.",
        # ... continue adding all IFRS 16 items from your bank here
    ],
    "IFRS 1": [
        "Verify that the fair value as deemed cost election was properly applied and disclosed for each relevant asset class.",
        "Check that the entity considered and properly applied the deemed cost exemptions available under IFRS 1.",
        "Verify that fair value adjustments on transition are recognized in retained earnings, not in revaluation surplus.",
        "Check that the deemed cost election is properly documented and applied consistently to eligible assets.",
        "Verify that the decision not to use deemed cost exemptions is properly justified and disclosed.",
        "Check that deemed cost election requires fair values that are reliably measurable at the transition date.",
        "Verify that the impact of deemed cost elections is properly quantified and disclosed in the transition disclosures.",
        "Check that fair values used as deemed cost are based on appropriate valuation techniques and assumptions.",
        "Verify that the fair values used as deemed cost and the resulting adjustments are properly disclosed.",
        "Check that deemed cost elections are applied consistently to similar assets across the Group.",
        # ... continue adding all IFRS 1 items from your bank here
    ]
}
