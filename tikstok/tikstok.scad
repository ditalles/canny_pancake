// =====================================================================
//  Tikstok (tick stick / spiling stick), 3D-printbaar
//  Om hoeken en vormen over te nemen: punt in het hoekpunt zetten,
//  omtrek of streep + keep aftekenen, later precies terugleggen.
// =====================================================================

// ---------- MATEN (pas aan) ----------
lengte  = 170;   // mm  (170 past recht op een A1 mini; tot ±240 schuin op het bed)
breedte = 20;    // mm
dikte   = 4;     // mm

hoek_A  = 40;    // graden, symmetrische punt A (voor hoeken tot ±140°)
hoek_B  = 25;    // graden, scherpe beitelpunt B langs de rechte onderkant (voor spitse hoeken)

// Keepjes: [positie vanaf punt A in mm, breedte, diepte]
keep_v_boven      = [45, 6, 4];    // 1: V-keep in de bovenkant
keep_dubbel_onder = [76, 6, 4];    // 2: dubbele V-keep in de onderkant (2 V's naast elkaar)
keep_vierkant     = [100, 5, 3];   // 3: vierkante keep in de bovenkant

tekst_diepte  = 0.6;  // mm, verzonken
tekst_grootte = 4.5;  // mm

// ---------- AFGELEID ----------
la = (breedte / 2) / tan(hoek_A / 2);   // lengte punt A
lb = breedte / tan(hoek_B);              // lengte punt B
B  = breedte;

assert(la + lb + 40 < lengte, "Stok te kort voor deze punthoeken");
assert(keep_v_boven[0] > la + 8 && keep_vierkant[0] < lengte - lb - 8,
       "Keepjes moeten tussen de twee punten liggen");

// ---------- OMTREK ----------
function v_onder(p) = let(x = p[0], w = p[1], d = p[2])
    [[x - w/2, 0], [x, d], [x + w/2, 0]];

onderkant = concat(
    [[la, 0]],
    v_onder([keep_dubbel_onder[0] - keep_dubbel_onder[1] * 0.6,
             keep_dubbel_onder[1], keep_dubbel_onder[2]]),
    v_onder([keep_dubbel_onder[0] + keep_dubbel_onder[1] * 0.6,
             keep_dubbel_onder[1], keep_dubbel_onder[2]]),
    [[lengte, 0]]                                   // punt B (op de rechte onderkant)
);

bovenkant = concat(
    [[lengte - lb, B]],
    [[keep_vierkant[0] + keep_vierkant[1]/2, B],
     [keep_vierkant[0] + keep_vierkant[1]/2, B - keep_vierkant[2]],
     [keep_vierkant[0] - keep_vierkant[1]/2, B - keep_vierkant[2]],
     [keep_vierkant[0] - keep_vierkant[1]/2, B]],
    [[keep_v_boven[0] + keep_v_boven[1]/2, B],
     [keep_v_boven[0], B - keep_v_boven[2]],
     [keep_v_boven[0] - keep_v_boven[1]/2, B]],
    [[la, B]]
);

omtrek = concat([[0, B / 2]], onderkant, bovenkant);   // [0, B/2] = punt A

module label(t, x, y, s = tekst_grootte) {
    translate([x, y, dikte - tekst_diepte])
        linear_extrude(tekst_diepte + 0.01)
            text(t, size = s, halign = "center", valign = "center",
                 font = "Liberation Sans:style=Bold");
}

difference() {
    linear_extrude(dikte) polygon(omtrek);
    label("A", la + 6, B / 2);
    label("B", lengte - lb - 2, B * 0.32, 4);
    label("1", keep_v_boven[0], B - keep_v_boven[2] - 4.5);
    label("2", keep_dubbel_onder[0], keep_dubbel_onder[2] + 4.5);
    label("3", keep_vierkant[0], B - keep_vierkant[2] - 4.5);
}
