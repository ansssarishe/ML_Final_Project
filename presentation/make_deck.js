// builds presentation/RentScope_Almaty.pptx from the project's figures
// usage: npm install pptxgenjs   then   node presentation/make_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const FIG = (f) => path.join(ROOT, "data/results/figures", f);
const OUT = path.join(__dirname, "RentScope_Almaty.pptx");

// colours: navy for title slides, the two market colours used in every chart (daily blue, monthly orange)
const NAVY = "1B2A41", BLUE = "257DE0", ORANGE = "F47230", INK = "191919", GREY = "666666", LIGHT = "F2F5F9",
  GREEN = "0AAC23", RED = "DC3C3D", YELLOW = "FBB315", WHITE = "FFFFFF";
const HEAD = "Cambria", BODY = "Calibri";

// png size from the file header, so images keep their aspect ratio
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function image(slide, file, x, y, maxW, maxH) {
  const s = pngSize(file);
  let w = maxW, h = (maxW * s.h) / s.w;
  if (h > maxH) { h = maxH; w = (maxH * s.w) / s.h; }
  slide.addImage({ path: file, x: x + (maxW - w) / 2, y, w, h });
  return { w, h };
}

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.author = "KBTU ML final project";
pres.title = "RentScope Almaty";

function title(slide, text, sub) {
  slide.addText(text, { x: 0.5, y: 0.3, w: 9, h: 0.6, fontFace: HEAD, fontSize: 28, bold: true, color: INK,
    margin: 0, isTextBox: true });
  if (sub) slide.addText(sub, { x: 0.5, y: 0.88, w: 9, h: 0.4, fontFace: BODY, fontSize: 14, color: GREY,
    margin: 0, isTextBox: true });
}
function footer(slide, n) {
  slide.addText(`RentScope Almaty  ·  ${n}`, { x: 7.5, y: 5.25, w: 2, h: 0.25, fontFace: BODY, fontSize: 9,
    color: "999999", align: "right", margin: 0, isTextBox: true });
}
function card(slide, x, y, w, h, head, body, color) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: LIGHT }, line: { color: LIGHT },
    rectRadius: 0.08 });
  slide.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.22, w: 0.22, h: 0.22, fill: { color }, line: { color } });
  slide.addText(head, { x: x + 0.55, y: y + 0.12, w: w - 0.7, h: 0.42, fontFace: BODY, fontSize: 16, bold: true,
    color: INK, margin: 0, valign: "middle", isTextBox: true });
  slide.addText(body, { x: x + 0.2, y: y + 0.6, w: w - 0.4, h: h - 0.7, fontFace: BODY, fontSize: 14, color: INK,
    margin: 0, valign: "top", isTextBox: true });
}
function stat(slide, x, y, w, big, small, color) {
  slide.addText(big, { x, y, w, h: 0.75, fontFace: HEAD, fontSize: 40, bold: true, color, margin: 0,
    isTextBox: true });
  slide.addText(small, { x, y: y + 0.75, w, h: 0.5, fontFace: BODY, fontSize: 12, color: GREY, margin: 0,
    valign: "top", isTextBox: true });
}
let n = 0;

// 1 ---------------------------------------------------------------- title
{
  const s = pres.addSlide(); n++;
  s.background = { color: NAVY };
  s.addText("RentScope Almaty", { x: 0.6, y: 1.3, w: 8.8, h: 0.9, fontFace: HEAD, fontSize: 44, bold: true,
    color: WHITE, margin: 0, isTextBox: true });
  s.addText("Is this rent fair? Price evaluation for tourists and residents", { x: 0.6, y: 2.2, w: 8.8, h: 0.5,
    fontFace: BODY, fontSize: 20, color: "CADCFC", margin: 0, isTextBox: true });
  s.addText("Machine Learning · final project · KBTU · December 2026", { x: 0.6, y: 3.6, w: 8.8, h: 0.35,
    fontFace: BODY, fontSize: 14, color: "AAB6C8", margin: 0, isTextBox: true });
  s.addText("github.com/ansssarishe/ML_Final_Project", { x: 0.6, y: 3.95, w: 8.8, h: 0.35, fontFace: BODY,
    fontSize: 14, color: "AAB6C8", margin: 0, isTextBox: true,
    hyperlink: { url: "https://github.com/ansssarishe/ML_Final_Project" } });
  s.addNotes("Hi. My project is RentScope Almaty: it tells you whether the rent of an Almaty apartment on " +
    "Krisha.kz is fair, both for tourists renting by the night and for residents renting by the month.");
}

// 2 ---------------------------------------------------------------- problem
{
  const s = pres.addSlide(); n++;
  title(s, "The question everyone renting in Almaty has", "Krisha.kz shows thousands of offers, but no fair price for rent");
  const W = 2.85, G = 0.225;
  card(s, 0.5, 1.6, W, 2.6, "Tourist", "Rents for a few nights. Is 25,000 ₸ a night normal here, or a trap? " +
    "Is the area good for a visitor?", BLUE);
  card(s, 0.5 + W + G, 1.6, W, 2.6, "Resident", "Rents for a year. Which districts fit my budget? " +
    "Is this flat overpriced compared with similar ones?", ORANGE);
  card(s, 0.5 + 2 * (W + G), 1.6, W, 2.6, "Owner", "Has a flat. Should I rent it by the night or by the month? " +
    "What price should I ask?", GREEN);
  s.addText("RentScope: fair price + verdict (good deal / fair / overpriced / suspicious) + reasons + tourist rating 0–10",
    { x: 0.5, y: 4.45, w: 9, h: 0.5, fontFace: BODY, fontSize: 14, bold: true, color: NAVY, margin: 0,
      isTextBox: true });
  footer(s, n);
  s.addNotes("Three kinds of users. Two markets are modelled separately: daily rent in tenge per night and " +
    "monthly rent in tenge per month, because they behave differently. The main focus is tourists.");
}

// 3 ---------------------------------------------------------------- data
{
  const s = pres.addSlide(); n++;
  title(s, "Own data: all Almaty rent listings, 28 Nov", "Saved by hand (Krisha has a bot check), enriched with open data");
  stat(s, 0.5, 1.45, 2.1, "8,179", "listings after cleaning\n4,488 daily · 3,691 monthly", BLUE);
  stat(s, 0.5, 2.75, 2.1, "59", "features: card, location,\nair, tourist, 2GIS, text", ORANGE);
  stat(s, 0.5, 4.05, 2.1, "6,000", "₸ per m² a month (median)\nofficial BNS figure: 5,965 ₸", NAVY);
  image(s, FIG("price_map.png"), 2.8, 1.45, 6.7, 3.6);
  footer(s, n);
  s.addNotes("Krisha blocks scrapers, and I did not bypass that: I saved 454 search pages by hand with a small " +
    "bookmarklet and parsed them offline. Addresses were geocoded with OpenStreetMap and 2GIS. Then I added " +
    "distances to the centre, metro, parks, cafés and sights from OpenStreetMap, ratings and travel times from " +
    "2GIS, elevation and air quality from 158 PM2.5 sensors. The median rent per square metre matches the " +
    "official statistics almost exactly, so the sample is representative.");
}

// 4 ---------------------------------------------------------------- method
{
  const s = pres.addSlide(); n++;
  title(s, "Honest evaluation: unseen buildings only", "Flats in one building share owner and price, so a random split leaks");
  const steps = [
    ["1", "Target = log(price)", "prices are very skewed; errors become relative"],
    ["2", "Split by building", "80% train / 20% test buildings; random split looks 0.6 pp better only from leakage"],
    ["3", "10 models, 5 tuned", "5-fold GroupKFold + randomized search on the training buildings"],
    ["4", "One final test", "+ bootstrap over buildings → 95% confidence intervals"],
  ];
  steps.forEach(([num, head, body], i) => {
    const y = 1.5 + i * 0.9;
    s.addShape(pres.shapes.OVAL, { x: 0.5, y, w: 0.6, h: 0.6, fill: { color: i === 3 ? ORANGE : BLUE },
      line: { color: WHITE } });
    s.addText(num, { x: 0.5, y, w: 0.6, h: 0.6, fontFace: HEAD, fontSize: 20, bold: true, color: WHITE,
      align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(head, { x: 1.3, y: y - 0.02, w: 8, h: 0.34, fontFace: BODY, fontSize: 16, bold: true, color: INK,
      margin: 0, isTextBox: true });
    s.addText(body, { x: 1.3, y: y + 0.3, w: 8, h: 0.32, fontFace: BODY, fontSize: 14, color: GREY, margin: 0,
      isTextBox: true });
  });
  footer(s, n);
  s.addNotes("Some buildings have up to 92 listings, often from the same agency at the same price. If such a " +
    "building is in both train and test, the model just remembers it. So every split is by building. Each " +
    "preprocessing choice (scaler, imputation, encoding, log of skewed columns) was tested separately in notebook 02.");
}

// 5 ---------------------------------------------------------------- results chart
{
  const s = pres.addSlide(); n++;
  title(s, "XGBoost wins, but only just", "Test MAPE on unseen buildings (card + location features), lower is better");
  const models = ["Median guess", "Linear regr.", "KNN", "SVR", "Random Forest", "XGBoost"];
  s.addChart(pres.charts.BAR, [
    { name: "daily", labels: models, values: [25.7, 15.0, 16.7, 14.9, 14.1, 13.9] },
    { name: "monthly", labels: models, values: [35.6, 16.7, 17.5, 15.5, 15.7, 15.5] },
  ], {
    x: 0.4, y: 1.35, w: 5.9, h: 3.8, barDir: "bar", barGapWidthPct: 60, chartColors: [BLUE, ORANGE],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: INK,
    dataLabelFormatCode: "0.0", dataLabelFontFace: "Calibri",
    catAxisLabelFontSize: 11, catAxisLabelColor: GREY, catAxisLabelFontFace: "Calibri", catAxisOrientation: "maxMin",
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "Calibri", legendColor: GREY,
  });
  card(s, 6.6, 1.45, 2.9, 1.65, "Final model", "13.2% a night, 15.0% a month\n(all features + description;\nslide 8)", BLUE);
  card(s, 6.6, 3.3, 2.9, 1.85, "With 95% CI", "XGBoost beats linear, KNN and the baseline, but is tied with " +
    "Random Forest and SVR", ORANGE);
  footer(s, n);
  s.addNotes("Every model is far better than the median guess, so the features carry real signal. Tuned XGBoost " +
    "is best, but the bootstrap shows it is statistically tied with Random Forest and, for monthly rent, SVR. " +
    "It is significantly better than linear regression, by about 1.2 points. I kept XGBoost because it is never " +
    "worse, fast, and it gives exact SHAP contributions for the explanations.");
}

// 6 ---------------------------------------------------------------- SHAP
{
  const s = pres.addSlide(); n++;
  title(s, "Nightly price: size. Monthly price: location", "Average effect of each feature on the fair price (SHAP, test set)");
  image(s, path.join(ROOT, "data/results/shap_importance.png"), 0.5, 1.4, 9, 3.6);
  footer(s, n);
  s.addNotes("For a night, rooms and area matter most: you pay for how many guests fit. For a month, area and " +
    "distance to the centre dominate, and location matters two to three times more than for daily rent.");
}

// 7 ---------------------------------------------------------------- tourist features negative result
{
  const s = pres.addSlide(); n++;
  title(s, "Do tourist amenities improve the prediction? No", "Sights, local food, hotels, 2GIS ratings and travel times");
  stat(s, 0.5, 1.5, 2.6, "≤ 0.13 pp", "change in test error\nfrom adding them", ORANGE);
  stat(s, 0.5, 2.85, 2.6, "0 of 6", "differences significant\n(bootstrap 95% CI)", BLUE);
  s.addText("They are already priced in through location. Their value: explaining a price and the tourist rating. " +
    "Same for clean air: PM2.5 ≈ elevation (r ≈ −0.9).", { x: 0.5, y: 4.1, w: 2.8, h: 1.1, fontFace: BODY,
    fontSize: 12, color: INK, margin: 0, valign: "top", isTextBox: true });
  image(s, FIG("tourist_ablation.png"), 3.5, 1.5, 6.0, 3.6);
  footer(s, n);
  s.addNotes("This was my main research question, and the answer is a clear negative result. Coordinates, " +
    "district and distance to the centre already contain what amenities tell the model. Even replacing " +
    "coordinates with amenities gives the same accuracy. The same holds for air quality: cleaner areas are more " +
    "expensive, but in Almaty clean air and being higher up near the mountains are almost the same variable.");
}

// 7b --------------------------------------------------------------- description text: the one that works
{
  const s = pres.addSlide(); n++;
  title(s, "What the description says does help", "TF-IDF of the listing text → Ridge → one extra feature for XGBoost");
  stat(s, 0.5, 1.5, 2.6, "−0.55 pp", "test error, both markets\n13.75 → 13.20% (daily)", BLUE);
  stat(s, 0.5, 2.85, 2.6, "15 of 15", "CV folds better,\nalso on never-seen texts", ORANGE);
  s.addText("Expensive words: Esentai, Metropole, 4YOU, parking, townhouse. Cheap: toilet, fridge, partly " +
    "furnished. The text names the exact complex and the flat's class.", { x: 0.5, y: 4.1, w: 2.8, h: 1.1,
    fontFace: BODY, fontSize: 12, color: INK, margin: 0, valign: "top", isTextBox: true });
  image(s, FIG("text_by_rooms.png"), 3.5, 1.5, 6.0, 3.6);
  footer(s, n);
  s.addNotes("After the negative result with amenities, the listing text was the first addition that clearly " +
    "helps. The text model predicts the price from the description alone, and its prediction goes into XGBoost. " +
    "To avoid leakage it is always computed by a text model that did not see the listing's building. The gain " +
    "is significant for daily rent and borderline for monthly, and it stays the same on texts never seen in " +
    "training, so it is not just memorised agency copy-paste. It helps typical flats, not the biggest ones.");
}

// 8 ---------------------------------------------------------------- tourist rating
{
  const s = pres.addSlide(); n++;
  title(s, "Tourist rating 0–10: Medeu and Almaly on top", "Sights 25% · food 20% · getting around 25% · hotels & nightlife 15% · clean air 15%");
  image(s, FIG("tourist_rating_map.png"), 0.5, 1.4, 6.3, 3.7);
  const rows = [["Medeu", "7.5"], ["Almaly", "7.3"], ["Bostandyk", "5.2"], ["Auezov", "3.9"], ["Turksib", "3.6"],
    ["Zhetysu", "3.5"], ["Nauryzbay", "2.8"], ["Alatau", "2.4"]];
  s.addTable([[{ text: "district", options: { bold: true, color: GREY } }, { text: "median", options: { bold: true, color: GREY, align: "right" } }],
    ...rows.map(([d, v]) => [d, { text: v, options: { align: "right" } }])],
  { x: 7.1, y: 1.45, w: 2.4, colW: [1.6, 0.8], fontFace: BODY, fontSize: 12, color: INK, rowH: 0.3,
    border: { type: "solid", pt: 0.5, color: "DDDDDD" } });
  s.addText("Best band: +18% per night, +41% per month vs worst", { x: 7.1, y: 4.35, w: 2.4, h: 0.7,
    fontFace: BODY, fontSize: 12, bold: true, color: NAVY, margin: 0, isTextBox: true });
  footer(s, n);
  s.addNotes("Each part is a percentile among Almaty listings, so 10 means best in the city. Higher-rated areas " +
    "are more expensive, more so for residents than for tourists. One month of rent equals about 14 nights in " +
    "low-rated areas and 17 in high-rated ones.");
}

// 9 ---------------------------------------------------------------- verdicts
{
  const s = pres.addSlide(); n++;
  title(s, "From a prediction to a verdict", "Thresholds come from the model's own out-of-fold error, not a fixed ±10%");
  const rows = [
    ["suspicious", "below the 2.5th percentile", "< −29%", "< −32%", YELLOW],
    ["good deal", "2.5th – 20th percentile", "−29 … −13%", "−32 … −13%", GREEN],
    ["fair price", "20th – 80th percentile", "−13 … +14%", "−13 … +14%", "B5B5B5"],
    ["overpriced", "above the 80th percentile", "> +14%", "> +14%", RED],
  ];
  const hdr = ["verdict", "asking vs fair price", "daily", "monthly"].map((t) => ({ text: t,
    options: { bold: true, color: GREY } }));
  s.addTable([hdr, ...rows.map(([v, r, d, m, c]) => [{ text: v, options: { bold: true, color: c === "B5B5B5" ? INK : c } }, r, d, m])],
    { x: 0.5, y: 1.5, w: 5.4, colW: [1.2, 2.2, 1.0, 1.0], fontFace: BODY, fontSize: 12, color: INK, rowH: 0.38,
      border: { type: "solid", pt: 0.5, color: "DDDDDD" } });
  s.addText("“Good deal” = cheaper than ~80% of comparable listings, after everything the model knows. " +
    "Reasons come from SHAP: size, district, metro, sights, renovation …", { x: 0.5, y: 3.65, w: 5.4, h: 1.2,
    fontFace: BODY, fontSize: 14, color: INK, margin: 0, valign: "top", isTextBox: true });
  image(s, FIG("verdicts.png"), 6.1, 1.5, 3.4, 3.4);
  footer(s, n);
  s.addNotes("My first version used plus or minus 10 percent, but the model's typical error is bigger, so half " +
    "of all listings got a verdict just from noise. Now the thresholds are percentiles of the model's own " +
    "out-of-fold errors. The suspicious list starts with clear data errors, like a 10-room flat for 3,000 tenge.");
}

// 10 ---------------------------------------------------------------- system
{
  const s = pres.addSlide(); n++;
  title(s, "The system", "FastAPI + Streamlit in Docker, models versioned in MLflow");
  image(s, path.join(ROOT, "docs/architecture.png"), 0.5, 1.35, 5.9, 3.85);
  card(s, 6.6, 1.4, 2.9, 1.75, "App", "paste a listing → verdict on a price bar, reasons, how sure · map · owner prices", BLUE);
  card(s, 6.6, 3.35, 2.9, 1.8, "In production", "weekly re-save → retrain → promote only if not worse (MLflow) → monitor error", ORANGE);
  footer(s, n);
  s.addNotes("Here I show the app live: the map, clicking a listing, checking an address, and the owner " +
    "calculator. In production the pages would be re-saved weekly, the model retrained and registered in MLflow, " +
    "and the API would switch to the new version only if its test error is not worse than the current one.");
}

// 10b --------------------------------------------------------------- the app
{
  const s = pres.addSlide(); n++;
  title(s, "The app: paste a listing, get a verdict", "Streamlit front end, everything computed by the FastAPI service");
  image(s, path.join(ROOT, "docs/app_check.png"), 0.5, 1.35, 5.9, 3.85);
  card(s, 6.6, 1.35, 2.9, 1.15, "Paste the listing", "text → rooms, area, price, address, description", BLUE);
  card(s, 6.6, 2.65, 2.9, 1.15, "Price bar + reasons", "where the price sits; what raises or lowers it", ORANGE);
  card(s, 6.6, 3.95, 2.9, 1.2, "How sure", "typical error for similar flats: 13% … 25% (4+ rooms)", GREEN);
  footer(s, n);
  s.addNotes("This is the Check a listing tab. I copy a Krisha listing, paste it, and the app reads rooms, area, " +
    "floor, price, address and the description with regular expressions; nothing is downloaded. The bar shows " +
    "where the asking price sits between suspicious and overpriced. The note under it says how sure the model " +
    "is, from its measured error on similar flats: about 13 percent for small flats, 25 percent for big ones.");
}

// 11 ---------------------------------------------------------------- conclusions
{
  const s = pres.addSlide(); n++;
  s.background = { color: NAVY };
  s.addText("What I learned", { x: 0.6, y: 0.4, w: 8.8, h: 0.6, fontFace: HEAD, fontSize: 32, bold: true,
    color: WHITE, margin: 0, isTextBox: true });
  const pts = [
    "Fair rent is predictable to ≈13% (night) and ≈15% (month), about half the error of a median guess",
    "Size drives nightly prices; location drives monthly ones",
    "Tourist amenities and clean air are already priced in; the listing text is not, and it helps",
    "Honest evaluation (by building + confidence intervals) turned several “winners” into ties",
  ];
  s.addText(pts.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < pts.length - 1 } })),
    { x: 0.6, y: 1.2, w: 8.8, h: 2.3, fontFace: BODY, fontSize: 16, color: WHITE, paraSpaceAfter: 8, margin: 0,
      valign: "top", isTextBox: true });
  s.addText("Limitations: asking prices, one snapshot (“good deals” not yet validated over time), " +
    "only the search card (no photos), big flats predicted badly (22–25%)", { x: 0.6, y: 3.7, w: 8.8, h: 0.8,
    fontFace: BODY, fontSize: 14, color: "CADCFC", margin: 0, valign: "top", isTextBox: true });
  s.addText("Thank you! Questions?", { x: 0.6, y: 4.6, w: 8.8, h: 0.5, fontFace: HEAD, fontSize: 20, bold: true,
    color: WHITE, margin: 0, isTextBox: true });
  s.addNotes("The next step that matters most is re-saving the same pages every week, to check whether listings " +
    "called good deals really disappear faster. That would validate the verdicts.");
}

pres.writeFile({ fileName: OUT }).then(() => console.log("saved", OUT));
