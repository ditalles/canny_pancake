// =====================================================================
//  Parametrische scharniermal voor bovenfrees met kopieerring
//  U-vormige mal met aanslaglip, voor scharnieruitsparingen in een
//  raamkozijn of raam.
// =====================================================================

// ---------- SCHARNIER EN FREES (pas deze aan) ----------
scharnier_hoogte      = 76.0;  // mm, lengte van het scharnierblad (bijv. 75 of 76)
scharnier_bladbreedte = 30.0;  // mm, van achterkant blad tot voorkant kozijn/knokkel-aanslag
kopieerring_diameter  = 16.0;  // mm, Makita DRT50 invalvoet = 16 mm
frees_diameter        = 6.0;   // mm, 2-snijder groeffrees
speling               = 0.2;   // mm, extra tolerantie voor het printen

// ---------- MAL ----------
plaat_hoogte  = 175;  // mm, in de richting van de scharnierhoogte (175 past op een A1 mini)
plaat_breedte = 140;  // mm, in de richting van de bladbreedte (incl. lip)
plaat_dikte   = 6;    // mm

wand_hoogte = 10;     // mm, geleidewand boven op de plaat (min. 10)
wand_dikte  = 12;     // mm

lip_hoogte  = 15;     // mm, hoe ver de aanslaglip onder de plaat uitsteekt
lip_dikte   = 10;     // mm

tekst_grootte = 8;    // mm
tekst_diepte  = 1.0;  // mm, hoe diep de tekst verzonken is

// "staand"  = printbaar zonder support: op de voorkant (lip-kant) op het bed
// "gebruik" = zoals de mal op het kozijn ligt (alleen om te bekijken)
orientatie = "staand";

$fn = 96;

// ---------- AFGELEIDE MATEN (niet aanpassen) ----------
frees_offset = (kopieerring_diameter - frees_diameter) / 2;
binnen_h     = scharnier_hoogte + 2 * frees_offset + speling;     // binnenmaat U, langs het scharnier
binnen_d     = scharnier_bladbreedte + frees_offset + speling;    // vanaf binnenkant lip tot achterwand
hoek_r       = kopieerring_diameter / 2;                          // afronding binnenhoeken
label        = str(scharnier_hoogte, "x", scharnier_bladbreedte,
                   " | R", kopieerring_diameter, " F", frees_diameter);
tekst_y      = (binnen_d + wand_dikte + plaat_breedte - lip_dikte) / 2;

// ---------- CONTROLES ----------
assert(kopieerring_diameter > frees_diameter, "Kopieerring moet groter zijn dan de frees");
assert(hoek_r <= binnen_h / 2, "Kopieerring te groot voor deze scharnierhoogte");
assert(binnen_h + 2 * wand_dikte <= plaat_hoogte, "Plaat te smal voor de U met wanden");
assert(binnen_d + wand_dikte + tekst_grootte + 4 <= plaat_breedte - lip_dikte,
       "Plaat te kort: geen ruimte achter de U voor wand en tekst");

echo(str("Offset kopieerring = ", frees_offset, " mm"));
echo(str("Binnenmaat U = ", binnen_h, " x ", binnen_d, " mm"));

// ---------- ONDERDELEN ----------
// Coördinaten: X = langs het scharnier (midden = 0)
//              Y = diepte; y = 0 is de binnenkant van de aanslaglip (voorkant kozijn)
//              Z = 0 is de onderkant van de plaat (ligt op het kozijn)

// U-uitsparing in 2D: open aan de voorkant, achter afgeronde hoeken
module uitsparing_2d() {
    hull() {
        translate([-binnen_h / 2, -lip_dikte - 1]) square([binnen_h, 0.01]);
        for (sx = [-1, 1])
            translate([sx * (binnen_h / 2 - hoek_r), binnen_d - hoek_r])
                circle(r = hoek_r);
    }
}

// Geleidewanden rondom de U (zijkanten + achterkant)
module wanden_2d() {
    difference() {
        translate([-binnen_h / 2 - wand_dikte, -lip_dikte])
            square([binnen_h + 2 * wand_dikte, lip_dikte + binnen_d + wand_dikte]);
        uitsparing_2d();
    }
}

module plaat() {
    translate([-plaat_hoogte / 2, -lip_dikte, 0])
        cube([plaat_hoogte, plaat_breedte, plaat_dikte]);
}

module aanslaglip() {
    translate([-plaat_hoogte / 2, -lip_dikte, -lip_hoogte])
        cube([plaat_hoogte, lip_dikte, lip_hoogte]);
}

module mal() {
    difference() {
        union() {
            plaat();
            aanslaglip();
            translate([0, 0, plaat_dikte])
                linear_extrude(height = wand_hoogte) wanden_2d();
        }
        // U-uitsparing door plaat, wanden en lip
        translate([0, 0, -lip_hoogte - 1])
            linear_extrude(height = lip_hoogte + plaat_dikte + wand_hoogte + 2)
                uitsparing_2d();
        // Verzonken tekst op de bovenkant van de plaat, achter de U
        translate([0, tekst_y, plaat_dikte - tekst_diepte])
            linear_extrude(height = tekst_diepte + 0.01)
                text(label, size = tekst_grootte, halign = "center", valign = "center",
                     font = "Liberation Sans:style=Bold");
    }
}

// ---------- PLAATSING OP HET BED ----------
if (orientatie == "staand") {
    // Voorkant (plaatrand + lip) op het bed, plaat staat rechtop.
    // Geen support nodig; alleen de achterwand overbrugt de U.
    translate([0, 0, lip_dikte]) rotate([90, 0, 0]) mal();
} else {
    mal();
}
