# Met à jour la table des matières d'un .docx et l'exporte en PDF (Word),
# ou exporte un .pptx en PDF (PowerPoint).
# Usage : powershell -File tools/office_export.ps1 <chemin_absolu_fichier>
param([string]$Path)
$ext = [IO.Path]::GetExtension($Path).ToLower()
$pdf = [IO.Path]::ChangeExtension($Path, ".pdf")
if ($ext -eq ".docx") {
    $w = New-Object -ComObject Word.Application
    $w.Visible = $false
    $d = $w.Documents.Open($Path)
    foreach ($t in $d.TablesOfContents) { $t.Update() }
    $d.Fields.Update() | Out-Null
    $d.Save()
    $d.ExportAsFixedFormat($pdf, 17)
    "pages: " + $d.ComputeStatistics(2)
    $d.Close()
    $w.Quit()
} elseif ($ext -eq ".pptx") {
    $p = New-Object -ComObject PowerPoint.Application
    $pr = $p.Presentations.Open($Path, $true, $false, $false)
    $pr.SaveAs($pdf, 32)
    "slides: " + $pr.Slides.Count
    $pr.Close()
    $p.Quit()
}
"pdf: $pdf"
