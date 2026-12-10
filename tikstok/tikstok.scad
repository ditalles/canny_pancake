// =====================================================================
//  Tikstok (tick stick / spiling stick), 3D-printbaar
//  Om hoeken en vormen over te nemen: punt in het hoekpunt zetten,
//  langs de rechte kant en door een halve ronding aftekenen,
//  later precies terugleggen.
// =====================================================================

// ---------- MATEN (pas aan) ----------
lengte  = 170;   // mm  (170 past recht op een A1 mini; tot ±240 schuin op het bed)
breedte = 20;    // mm
dikte   = 4;     // mm

hoek_A  = 40;    // graden, symmetrische punt A (voor hoeken tot ±140°)
hoek_B  = 25;    // graden, scherpe beitelpunt B langs de rechte onderkant (voor spitse hoeken)

// Halve rondjes in de rand: [positie vanaf punt A in mm, diameter]
rond_1 = [48, 12];             // 1: één halve ronding Ø12 in de bovenkant
rond_2 = [[72, 8], [83, 8]];   // 2: twee kleine halve rondingen Ø8 in de onderkant
rond_3 = [105, 16];            // 3: één grote halve ronding Ø16 in de bovenkant

tekst_diepte  = 0.6;  // mm, verzonken
tekst_grootte = 4.5;  // mm

$fn = 96;

// ---------- AFGELEID ----------
la = (breedte / 2) / tan(hoek_A / 2);   // lengte punt A
lb = breedte / tan(hoek_B);              // lengte punt B
B  = breedte;

assert(la + lb + 40 < lengte, "Stok te kort voor deze punthoeken");
assert(rond_1[0] - rond_1[1] / 2 > la + 4 && rond_3[0] + rond_3[1] / 2 < lengte - lb - 4,
       "Rondjes moeten tussen de twee punten liggen");
assert(rond_3[1] / 2 < B - 6, "Ronding 3 te diep voor deze breedte");

// Omtrek: punt A links, punt B rechts op de rechte onderkant
omtrek = [[0, B / 2], [la, 0], [lengte, 0], [lengte - lb, B], [la, B]];

module label(t, x, y, s = tekst_grootte) {
    translate([x, y, dikte - tekst_diepte])
        linear_extrude(tekst_diepte + 0.01)
            text(t, size = s, halign = "center", valign = "center",
                 font = "Liberation Sans:style=Bold");
}

difference() {
    linear_extrude(dikte) difference() {
        polygon(omtrek);
        translate([rond_1[0], B]) circle(d = rond_1[1]);
        for (r = rond_2) translate([r[0], 0]) circle(d = r[1]);
        translate([rond_3[0], B]) circle(d = rond_3[1]);
    }
    label("A", la + 4, B / 2);
    label("B", lengte - lb - 2, B * 0.32, 4);
    label("1", rond_1[0], B - rond_1[1] / 2 - 4);
    label("2", (rond_2[0][0] + rond_2[1][0]) / 2, rond_2[0][1] / 2 + 5);
    label("3", rond_3[0], B - rond_3[1] / 2 - 3.2, 3.8);
}
