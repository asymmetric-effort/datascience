import { test, expect } from '@playwright/test';

test('docs page shows documentation sections', async ({ page }) => {
  await page.goto('/#/docs');
  await expect(page.locator('h2:has-text("Overview")')).toBeVisible();
  await expect(page.locator('h2:has-text("Getting Started")')).toBeVisible();
  await expect(page.locator('h2:has-text("CLI Reference")')).toBeVisible();
});

test('api page shows package types', async ({ page }) => {
  await page.goto('/#/api');
  await expect(page.locator('text=BayesianNetwork').first()).toBeVisible();
  await expect(page.locator('text=VariableElimination').first()).toBeVisible();
});

test('api page shows vizgo section with chart types', async ({ page }) => {
  await page.goto('/#/api');
  await expect(page.locator('text=LineChart').first()).toBeVisible();
  await expect(page.locator('text=ScatterPlot').first()).toBeVisible();
});

test('api page shows ml section with key algorithms', async ({ page }) => {
  await page.goto('/#/api');
  await expect(page.locator('text=LogisticRegression').first()).toBeVisible();
  await expect(page.locator('text=RandomForest').first()).toBeVisible();
});

test('api page shows prep section with transformers', async ({ page }) => {
  await page.goto('/#/api');
  await expect(page.locator('text=StandardScaler').first()).toBeVisible();
  await expect(page.locator('text=OneHotEncoder').first()).toBeVisible();
});

test('tutorials page shows Your First Chart tutorial', async ({ page }) => {
  await page.goto('/#/tutorials');
  await expect(page.locator('text=Your First Chart').first()).toBeVisible();
});

test('tutorials page shows Machine Learning Pipeline tutorial', async ({ page }) => {
  await page.goto('/#/tutorials');
  await expect(page.locator('text=Machine Learning Pipeline').first()).toBeVisible();
});

test('tutorials page shows Data Preprocessing tutorial', async ({ page }) => {
  await page.goto('/#/tutorials');
  await expect(page.locator('text=Data Preprocessing').first()).toBeVisible();
});

test('docs page shows vizgo architecture section', async ({ page }) => {
  await page.goto('/#/docs');
  await expect(page.locator('text=vizgo -- Visualization Package Architecture').first()).toBeVisible();
});

test('docs page shows ml architecture section', async ({ page }) => {
  await page.goto('/#/docs');
  await expect(page.locator('text=ml -- Machine Learning Package Architecture').first()).toBeVisible();
});

test('docs page shows prep architecture section', async ({ page }) => {
  await page.goto('/#/docs');
  await expect(page.locator('text=prep -- Preprocessing Package Architecture').first()).toBeVisible();
});

test('api page shows audit-gap algorithms', async ({ page }) => {
  await page.goto('/#/api');
  await expect(page.locator('text=ElasticNet').first()).toBeVisible();
  await expect(page.locator('text=AdaBoost').first()).toBeVisible();
  await expect(page.locator('text=BaggingClassifier').first()).toBeVisible();
  await expect(page.locator('text=ExtraTrees').first()).toBeVisible();
  await expect(page.locator('text=SVR').first()).toBeVisible();
  await expect(page.locator('text=AgglomerativeClustering').first()).toBeVisible();
  await expect(page.locator('text=TruncatedSVD').first()).toBeVisible();
  await expect(page.locator('text=KernelPCA').first()).toBeVisible();
});

test('api page shows pipeline and model selection types', async ({ page }) => {
  await page.goto('/#/api');
  await expect(page.locator('text=ColumnTransformer').first()).toBeVisible();
  await expect(page.locator('text=FeatureUnion').first()).toBeVisible();
  await expect(page.locator('text=CrossValScore').first()).toBeVisible();
  await expect(page.locator('text=MultiOutputClassifier').first()).toBeVisible();
});
