nextflow.enable.dsl=2
params.root = null
params.outdir = 'reproducibility_results'
process VERIFY_V81_FACTORIAL {
    publishDir params.outdir, mode: 'copy'
    output:
    path 'v81_factorial_audit.json'
    script:
    """
    python3 "${projectDir}/audit_v81.py" --root "${params.root}" --manifest "${projectDir}/v81_manifest.json" --out v81_factorial_audit.json
    """
}
process SELECTED_MODEL_FIGURES {
    publishDir params.outdir, mode: 'copy'
    input:
    path audit
    output:
    path 'selected_figures'
    script:
    """
    python3 "${projectDir}/selected_model_analysis.py" --root "${params.root}" --outdir selected_figures
    """
}
workflow {
    if (!params.root) error 'Supply --root with an authorized OtiteNet result tree'
    SELECTED_MODEL_FIGURES(VERIFY_V81_FACTORIAL())
}
