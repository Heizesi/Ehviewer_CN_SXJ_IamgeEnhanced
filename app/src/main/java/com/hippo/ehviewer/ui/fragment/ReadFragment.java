/*
 * Copyright 2016 Hippo Seven
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.hippo.ehviewer.ui.fragment;

import android.content.Context;
import android.net.Uri;
import android.os.Bundle;
import android.text.TextUtils;
import android.text.format.Formatter;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AlertDialog;
import androidx.preference.Preference;

import com.hippo.ehviewer.R;
import com.hippo.ehviewer.Settings;
import com.hippo.ehviewer.enhance.EnhanceBackend;
import com.hippo.ehviewer.enhance.EnhanceConfig;
import com.hippo.ehviewer.enhance.EnhanceDiagnosticsSnapshot;
import com.hippo.ehviewer.enhance.EnhanceModelFamily;
import com.hippo.ehviewer.enhance.EnhanceModelSpec;
import com.hippo.ehviewer.enhance.ImageEnhanceManager;
import com.hippo.ehviewer.enhance.ImageSizeGuard;
import com.hippo.ehviewer.enhance.ModelImportResult;
import com.hippo.ehviewer.enhance.QnnRuntimeEnv;
import com.hippo.ehviewer.util.ReadingRefreshRate;
import com.hippo.lib.yorozuya.SimpleHandler;
import com.hippo.preference.ListPreference;
import com.hippo.preference.SwitchPreference;
import com.hippo.util.ExceptionUtils;
import com.hippo.util.IoThreadPoolExecutor;

import java.util.List;

public class ReadFragment extends BasePreferenceFragmentCompat
        implements Preference.OnPreferenceChangeListener, Preference.OnPreferenceClickListener {

    private static final String KEY_IMAGE_ENHANCE_CATEGORY = "image_enhance_category";
    private static final String KEY_IMAGE_ENHANCE_IMPORT_MODEL = "image_enhance_import_model";
    private static final String KEY_IMAGE_ENHANCE_STATUS_MANAGE = "image_enhance_status_manage";

    @Nullable
    private SwitchPreference mEnhanceEnabledPref;
    @Nullable
    private ListPreference mEnhanceModelPref;
    @Nullable
    private ListPreference mEnhanceAnimModelPref;
    @Nullable
    private SwitchPreference mEnhanceFrameInterpPref;
    @Nullable
    private ListPreference mEnhanceScaleModePref;
    @Nullable
    private SwitchPreference mEnhanceShowBadgePref;
    @Nullable
    private SwitchPreference mEnhanceShowBadgeModelPref;
    @Nullable
    private Preference mImportModelPref;
    @Nullable
    private ListPreference mEnhancePerfModePref;
    @Nullable
    private ListPreference mEnhanceSkipThresholdPref;
    @Nullable
    private ListPreference mEnhancePreloadCountPref;
    @Nullable
    private Preference mStatusManagePref;

    private final ActivityResultLauncher<String[]> mImportModelLauncher =
            registerForActivityResult(new ActivityResultContracts.OpenDocument(), this::onModelDocumentPicked);

    /**
     * 设置->阅读界面
     * xml/read_settings.xml
     * @param savedInstanceState
     */
    @Override
    public void onCreatePreferences(@Nullable Bundle savedInstanceState, @Nullable String rootKey) {
        addPreferencesFromResource(R.xml.read_settings);
        if (!ReadingRefreshRate.isSupported()) {
            Preference preference = findPreference(Settings.KEY_READING_REFRESH_RATE);
            if (preference != null) {
                getPreferenceScreen().removePreference(preference);
            }
        }

        Preference enhanceCategory = findPreference(KEY_IMAGE_ENHANCE_CATEGORY);
        if (!QnnRuntimeEnv.isRuntimeSupportedSdk()) {
            if (enhanceCategory != null) {
                getPreferenceScreen().removePreference(enhanceCategory);
            }
            return;
        }

        mEnhanceEnabledPref = findPreference(Settings.KEY_IMAGE_ENHANCE_ENABLED);
        mEnhanceModelPref = findPreference(Settings.KEY_IMAGE_ENHANCE_MODEL_ID);
        mEnhanceAnimModelPref = findPreference(Settings.KEY_IMAGE_ENHANCE_ANIM_MODEL_ID);
        mEnhanceFrameInterpPref = findPreference(Settings.KEY_IMAGE_ENHANCE_FRAME_INTERPOLATION);
        mEnhanceScaleModePref = findPreference(Settings.KEY_IMAGE_ENHANCE_SCALE_MODE);
        mEnhanceShowBadgePref = findPreference(Settings.KEY_IMAGE_ENHANCE_SHOW_BADGE);
        mEnhanceShowBadgeModelPref = findPreference(Settings.KEY_IMAGE_ENHANCE_SHOW_BADGE_MODEL);
        mImportModelPref = findPreference(KEY_IMAGE_ENHANCE_IMPORT_MODEL);
        mEnhancePerfModePref = findPreference(Settings.KEY_IMAGE_ENHANCE_PERF_MODE);
        mEnhanceSkipThresholdPref = findPreference(Settings.KEY_IMAGE_ENHANCE_SKIP_HIGH_RES_THRESHOLD);
        mEnhancePreloadCountPref = findPreference(Settings.KEY_IMAGE_ENHANCE_PRELOAD_COUNT);
        mStatusManagePref = findPreference(KEY_IMAGE_ENHANCE_STATUS_MANAGE);

        if (mEnhanceEnabledPref != null) {
            mEnhanceEnabledPref.setOnPreferenceChangeListener(this);
        }
        if (mEnhanceModelPref != null) {
            mEnhanceModelPref.setOnPreferenceChangeListener(this);
        }
        if (mEnhanceAnimModelPref != null) {
            mEnhanceAnimModelPref.setOnPreferenceChangeListener(this);
        }
        if (mEnhanceFrameInterpPref != null) {
            mEnhanceFrameInterpPref.setOnPreferenceChangeListener(this);
        }
        if (mEnhanceScaleModePref != null) {
            mEnhanceScaleModePref.setOnPreferenceChangeListener(this);
        }
        if (mEnhanceShowBadgePref != null) {
            mEnhanceShowBadgePref.setOnPreferenceChangeListener(this);
        }
        if (mEnhanceShowBadgeModelPref != null) {
            mEnhanceShowBadgeModelPref.setOnPreferenceChangeListener(this);
        }
        if (mEnhancePerfModePref != null) {
            mEnhancePerfModePref.setOnPreferenceChangeListener(this);
        }
        if (mEnhanceSkipThresholdPref != null) {
            mEnhanceSkipThresholdPref.setOnPreferenceChangeListener(this);
        }
        if (mEnhancePreloadCountPref != null) {
            mEnhancePreloadCountPref.setOnPreferenceChangeListener(this);
        }
        if (mImportModelPref != null) {
            mImportModelPref.setOnPreferenceClickListener(this);
        }
        if (mStatusManagePref != null) {
            mStatusManagePref.setOnPreferenceClickListener(this);
        }

        syncEnhancePreferences();
    }

    @Override
    public void onResume() {
        super.onResume();
        if (QnnRuntimeEnv.isRuntimeSupportedSdk()) {
            syncEnhancePreferences();
        }
    }

    @Override
    public void onDestroyView() {
        mEnhanceEnabledPref = null;
        mEnhanceModelPref = null;
        mEnhanceAnimModelPref = null;
        mEnhanceFrameInterpPref = null;
        mEnhanceScaleModePref = null;
        mEnhanceShowBadgePref = null;
        mEnhanceShowBadgeModelPref = null;
        mImportModelPref = null;
        mEnhancePerfModePref = null;
        mEnhanceSkipThresholdPref = null;
        mEnhancePreloadCountPref = null;
        mStatusManagePref = null;
        super.onDestroyView();
    }

    private void syncEnhancePreferences() {
        if (mEnhanceEnabledPref != null) {
            mEnhanceEnabledPref.setChecked(Settings.getImageEnhanceEnabled());
        }
        if (mEnhanceFrameInterpPref != null) {
            mEnhanceFrameInterpPref.setChecked(Settings.getImageEnhanceFrameInterpolation());
        }
        refreshModelListPreference();
        // Work around com.hippo.preference.ListPreference.onSetInitialValue ignoring defaultValue when unset.
        if (mEnhanceScaleModePref != null) {
            mEnhanceScaleModePref.setValue(Settings.getImageEnhanceScaleMode());
        }
        if (mEnhanceShowBadgePref != null) {
            mEnhanceShowBadgePref.setChecked(Settings.getImageEnhanceShowBadge());
        }
        if (mEnhanceShowBadgeModelPref != null) {
            mEnhanceShowBadgeModelPref.setChecked(Settings.getImageEnhanceShowBadgeModel());
        }
        if (mEnhancePerfModePref != null) {
            mEnhancePerfModePref.setValue(Settings.getImageEnhancePerfMode());
        }
        if (mEnhanceSkipThresholdPref != null) {
            mEnhanceSkipThresholdPref.setValue(String.valueOf(Settings.getImageEnhanceSkipHighResThreshold()));
        }
        if (mEnhancePreloadCountPref != null) {
            mEnhancePreloadCountPref.setValue(String.valueOf(Settings.getImageEnhancePreloadCount()));
        }
        refreshStatusSummary();
    }

    private void refreshModelListPreference() {
        Context context = getContext();
        if (context == null || (mEnhanceModelPref == null && mEnhanceAnimModelPref == null)) {
            return;
        }
        ImageEnhanceManager manager = ImageEnhanceManager.getInstance(context);
        List<EnhanceModelFamily> families = manager.getModelFamilies();
        if (families.isEmpty()) {
            if (mEnhanceModelPref != null) mEnhanceModelPref.setEnabled(false);
            if (mEnhanceAnimModelPref != null) mEnhanceAnimModelPref.setEnabled(false);
            return;
        }

        CharSequence[] entries = new CharSequence[families.size()];
        CharSequence[] entryValues = new CharSequence[families.size()];
        String currentStaticId = manager.normalizeModelId(Settings.getImageEnhanceModelId());
        String currentAnimId = manager.normalizeModelId(Settings.getImageEnhanceAnimModelId());
        boolean foundStatic = false;
        boolean foundAnim = false;
        for (int i = 0; i < families.size(); i++) {
            EnhanceModelFamily family = families.get(i);
            entries[i] = family.localizedNameForLocale();
            entryValues[i] = family.getId();
            if (TextUtils.equals(family.getId(), currentStaticId)) {
                foundStatic = true;
            }
            if (TextUtils.equals(family.getId(), currentAnimId)) {
                foundAnim = true;
            }
        }
        if (!foundStatic) {
            currentStaticId = families.get(0).getId();
            Settings.putImageEnhanceModelId(currentStaticId);
        }
        if (!foundAnim) {
            currentAnimId = families.get(0).getId();
            Settings.putImageEnhanceAnimModelId(currentAnimId);
        }

        if (mEnhanceModelPref != null) {
            mEnhanceModelPref.setEnabled(true);
            mEnhanceModelPref.setEntries(entries);
            mEnhanceModelPref.setEntryValues(entryValues);
            mEnhanceModelPref.setValue(currentStaticId);
        }
        if (mEnhanceAnimModelPref != null) {
            mEnhanceAnimModelPref.setEnabled(true);
            mEnhanceAnimModelPref.setEntries(entries);
            mEnhanceAnimModelPref.setEntryValues(entryValues);
            mEnhanceAnimModelPref.setValue(currentAnimId);
        }
    }

    private void refreshStatusSummary() {
        Context context = getContext();
        if (context == null || mStatusManagePref == null) {
            return;
        }
        EnhanceDiagnosticsSnapshot snapshot = ImageEnhanceManager.getInstance(context).getDiagnosticsSnapshot();
        String backendText = snapshot.getActiveBackend() == EnhanceBackend.DISABLED
                ? getString(R.string.settings_read_image_enhance_backend_standby)
                : snapshot.getActiveBackend().localizedLabel();
        String cacheText = Formatter.formatShortFileSize(context, snapshot.getEpCacheBytes());
        String imageCacheText = Formatter.formatShortFileSize(context, snapshot.getImageCacheBytes());
        String lastCostText = snapshot.getLastPageDurationMs() > 0L
                ? getString(R.string.settings_read_image_enhance_last_cost_ms, snapshot.getLastPageDurationMs())
                : getString(R.string.settings_read_image_enhance_none);
        mStatusManagePref.setSummary(getString(
                R.string.settings_read_image_enhance_status_summary,
                backendText,
                cacheText,
                imageCacheText,
                lastCostText
        ));
    }

    @Override
    public boolean onPreferenceChange(@NonNull Preference preference, Object newValue) {
        String key = preference.getKey();
        if (Settings.KEY_IMAGE_ENHANCE_ENABLED.equals(key) && newValue instanceof Boolean) {
            Settings.putImageEnhanceEnabled((Boolean) newValue);
            refreshStatusSummary();
            return true;
        }
        if (Settings.KEY_IMAGE_ENHANCE_MODEL_ID.equals(key) && newValue instanceof String) {
            Settings.putImageEnhanceModelId((String) newValue);
            refreshStatusSummary();
            return true;
        }
        if (Settings.KEY_IMAGE_ENHANCE_ANIM_MODEL_ID.equals(key) && newValue instanceof String) {
            Settings.putImageEnhanceAnimModelId((String) newValue);
            refreshStatusSummary();
            return true;
        }
        if (Settings.KEY_IMAGE_ENHANCE_FRAME_INTERPOLATION.equals(key) && newValue instanceof Boolean) {
            Settings.putImageEnhanceFrameInterpolation((Boolean) newValue);
            refreshStatusSummary();
            return true;
        }
        if (Settings.KEY_IMAGE_ENHANCE_SCALE_MODE.equals(key) && newValue instanceof String) {
            Settings.putImageEnhanceScaleMode((String) newValue);
            refreshStatusSummary();
            return true;
        }
        if (Settings.KEY_IMAGE_ENHANCE_SHOW_BADGE.equals(key) && newValue instanceof Boolean) {
            Settings.putImageEnhanceShowBadge((Boolean) newValue);
            return true;
        }
        if (Settings.KEY_IMAGE_ENHANCE_SHOW_BADGE_MODEL.equals(key) && newValue instanceof Boolean) {
            Settings.putImageEnhanceShowBadgeModel((Boolean) newValue);
            return true;
        }
        if (Settings.KEY_IMAGE_ENHANCE_PERF_MODE.equals(key) && newValue instanceof String) {
            Settings.putImageEnhancePerfMode((String) newValue);
            refreshStatusSummary();
            return true;
        }
        if (Settings.KEY_IMAGE_ENHANCE_SKIP_HIGH_RES_THRESHOLD.equals(key) && newValue instanceof String) {
            Settings.putImageEnhanceSkipHighResThreshold(
                    ImageSizeGuard.parseSkipThreshold((String) newValue));
            refreshStatusSummary();
            return true;
        }
        if (Settings.KEY_IMAGE_ENHANCE_PRELOAD_COUNT.equals(key) && newValue instanceof String) {
            Settings.putImageEnhancePreloadCount(
                    ImageSizeGuard.parsePreloadCount((String) newValue));
            refreshStatusSummary();
            return true;
        }
        return false;
    }

    @Override
    public boolean onPreferenceClick(@NonNull Preference preference) {
        String key = preference.getKey();
        if (KEY_IMAGE_ENHANCE_IMPORT_MODEL.equals(key)) {
            launchModelPicker();
            return true;
        }
        if (KEY_IMAGE_ENHANCE_STATUS_MANAGE.equals(key)) {
            showStatusManageDialog();
            return true;
        }
        return false;
    }

    private void launchModelPicker() {
        try {
            mImportModelLauncher.launch(new String[]{"*/*"});
        } catch (Throwable e) {
            ExceptionUtils.throwIfFatal(e);
            Context context = getContext();
            if (context != null) {
                Toast.makeText(context, R.string.error_cant_find_activity, Toast.LENGTH_SHORT).show();
            }
        }
    }

    private void onModelDocumentPicked(@Nullable Uri uri) {
        Context context = getContext();
        if (uri == null || context == null) {
            return;
        }
        final Context appContext = context.getApplicationContext();
        setImportBusy(true);
        IoThreadPoolExecutor.Companion.getInstance().execute(() -> {
            ModelImportResult result = ImageEnhanceManager.getInstance(appContext).importCustomModel(uri);
            if (result instanceof ModelImportResult.Success) {
                Settings.putImageEnhanceModelId(((ModelImportResult.Success) result).getSpec().getId());
            }
            SimpleHandler.getInstance().post(() -> onModelImportFinished(result));
        });
    }

    private void onModelImportFinished(@NonNull ModelImportResult result) {
        if (!isAdded()) {
            return;
        }
        Context context = getContext();
        if (context == null) {
            return;
        }
        setImportBusy(false);
        if (result instanceof ModelImportResult.Success) {
            EnhanceModelSpec spec = ((ModelImportResult.Success) result).getSpec();
            refreshModelListPreference();
            refreshStatusSummary();
            Toast.makeText(
                    context,
                    getString(R.string.settings_read_image_enhance_import_success, spec.localizedNameForLocale()),
                    Toast.LENGTH_LONG
            ).show();
        } else if (result instanceof ModelImportResult.Failure) {
            String reason = ((ModelImportResult.Failure) result).getReason();
            new AlertDialog.Builder(context)
                    .setTitle(R.string.settings_read_image_enhance_import_failed_title)
                    .setMessage(getString(R.string.settings_read_image_enhance_import_failed_message, reason))
                    .setPositiveButton(android.R.string.ok, null)
                    .show();
        }
    }

    private void setImportBusy(boolean busy) {
        if (mImportModelPref == null) {
            return;
        }
        mImportModelPref.setEnabled(!busy);
        mImportModelPref.setSummary(busy
                ? R.string.settings_read_image_enhance_importing
                : R.string.settings_read_image_enhance_import_summary);
    }

    private void showStatusManageDialog() {
        Context context = getContext();
        if (context == null) {
            return;
        }
        ImageEnhanceManager manager = ImageEnhanceManager.getInstance(context);
        EnhanceDiagnosticsSnapshot snapshot = manager.getDiagnosticsSnapshot();
        List<EnhanceModelSpec> customModels = manager.getCustomModels();
        String cacheText = Formatter.formatShortFileSize(context, snapshot.getEpCacheBytes());
        String imageCacheText = Formatter.formatShortFileSize(context, snapshot.getImageCacheBytes());

        CharSequence[] actions = new CharSequence[]{
                getString(R.string.settings_read_image_enhance_action_diagnostics),
                getString(R.string.settings_read_image_enhance_action_clear_cache, cacheText),
                getString(R.string.settings_read_image_enhance_action_clear_image_cache, imageCacheText),
                getString(R.string.settings_read_image_enhance_action_delete_custom, customModels.size()),
        };

        new AlertDialog.Builder(context)
                .setTitle(R.string.settings_read_image_enhance_status_manage)
                .setItems(actions, (dialog, which) -> {
                    switch (which) {
                        case 0:
                            showDiagnosticsDialog();
                            break;
                        case 1:
                            clearEpCacheAsync();
                            break;
                        case 2:
                            clearEnhancedImageCacheAsync();
                            break;
                        case 3:
                            showDeleteCustomModelDialog();
                            break;
                        default:
                            break;
                    }
                })
                .setNegativeButton(android.R.string.cancel, null)
                .show();
    }

    private void showDiagnosticsDialog() {
        Context context = getContext();
        if (context == null) {
            return;
        }
        ImageEnhanceManager manager = ImageEnhanceManager.getInstance(context);
        EnhanceDiagnosticsSnapshot snapshot = manager.getDiagnosticsSnapshot();
        String none = getString(R.string.settings_read_image_enhance_none);

        String backendText = snapshot.getActiveBackend() == EnhanceBackend.DISABLED
                ? getString(R.string.settings_read_image_enhance_backend_standby)
                : snapshot.getActiveBackend().localizedLabel();

        String activeModelId = !TextUtils.isEmpty(snapshot.getActiveModelId())
                ? snapshot.getActiveModelId()
                : Settings.getImageEnhanceModelId();
        String modelLabel = manager.resolveModelFamilyName(activeModelId);

        String initText = snapshot.getLastInitMs() > 0L
                ? getString(
                        R.string.settings_read_image_enhance_diag_init_info,
                        snapshot.getLastInitMs(),
                        getString(snapshot.getLastCacheHit()
                                ? R.string.settings_read_image_enhance_yes
                                : R.string.settings_read_image_enhance_no)
                )
                : none;

        String pageText = snapshot.getLastPageDurationMs() > 0L
                ? getString(
                        R.string.settings_read_image_enhance_diag_page_info,
                        snapshot.getLastPageDurationMs(),
                        snapshot.getLastTileCount()
                )
                : none;

        String cacheText = Formatter.formatShortFileSize(context, snapshot.getEpCacheBytes());
        String imageCacheText = Formatter.formatShortFileSize(context, snapshot.getImageCacheBytes());
        String skipReason = !TextUtils.isEmpty(snapshot.getLastSkipReason())
                ? snapshot.getLastSkipReason()
                : none;
        String fallbackNote = !TextUtils.isEmpty(snapshot.getFallbackReason())
                ? snapshot.getFallbackReason()
                : none;

        String body = getString(
                R.string.settings_read_image_enhance_diag_body,
                snapshot.getSocName(),
                backendText,
                modelLabel,
                initText,
                pageText,
                cacheText,
                snapshot.getCompletedPages(),
                snapshot.getSkippedPages(),
                snapshot.getFailedPages(),
                skipReason,
                fallbackNote,
                imageCacheText
        );

        new AlertDialog.Builder(context)
                .setTitle(R.string.settings_read_image_enhance_action_diagnostics)
                .setMessage(body)
                .setPositiveButton(android.R.string.ok, null)
                .show();
    }

    private void clearEpCacheAsync() {
        Context context = getContext();
        if (context == null) {
            return;
        }
        final Context appContext = context.getApplicationContext();
        IoThreadPoolExecutor.Companion.getInstance().execute(() -> {
            int cleared = ImageEnhanceManager.getInstance(appContext).clearEpCache();
            SimpleHandler.getInstance().post(() -> {
                if (!isAdded()) {
                    return;
                }
                Context uiContext = getContext();
                if (uiContext == null) {
                    return;
                }
                refreshStatusSummary();
                Toast.makeText(
                        uiContext,
                        getString(R.string.settings_read_image_enhance_cache_cleared, cleared),
                        Toast.LENGTH_SHORT
                ).show();
            });
        });
    }

    private void clearEnhancedImageCacheAsync() {
        Context context = getContext();
        if (context == null) {
            return;
        }
        final Context appContext = context.getApplicationContext();
        IoThreadPoolExecutor.Companion.getInstance().execute(() -> {
            ImageEnhanceManager.getInstance(appContext).clearEnhancedImageCache();
            SimpleHandler.getInstance().post(() -> {
                if (!isAdded()) {
                    return;
                }
                Context uiContext = getContext();
                if (uiContext == null) {
                    return;
                }
                refreshStatusSummary();
                Toast.makeText(
                        uiContext,
                        R.string.settings_read_image_enhance_image_cache_cleared,
                        Toast.LENGTH_SHORT
                ).show();
            });
        });
    }

    private void showDeleteCustomModelDialog() {
        Context context = getContext();
        if (context == null) {
            return;
        }
        List<EnhanceModelSpec> customModels = ImageEnhanceManager.getInstance(context).getCustomModels();
        if (customModels.isEmpty()) {
            Toast.makeText(context, R.string.settings_read_image_enhance_no_custom_models, Toast.LENGTH_SHORT).show();
            return;
        }

        CharSequence[] names = new CharSequence[customModels.size()];
        for (int i = 0; i < customModels.size(); i++) {
            names[i] = customModels.get(i).localizedNameForLocale();
        }

        new AlertDialog.Builder(context)
                .setTitle(R.string.settings_read_image_enhance_delete_title)
                .setItems(names, (dialog, which) -> confirmDeleteCustomModel(customModels.get(which)))
                .setNegativeButton(android.R.string.cancel, null)
                .show();
    }

    private void confirmDeleteCustomModel(@NonNull EnhanceModelSpec spec) {
        Context context = getContext();
        if (context == null) {
            return;
        }
        String displayName = spec.localizedNameForLocale();
        new AlertDialog.Builder(context)
                .setTitle(R.string.settings_read_image_enhance_delete_title)
                .setMessage(getString(R.string.settings_read_image_enhance_delete_confirm, displayName))
                .setPositiveButton(android.R.string.ok, (dialog, which) -> deleteCustomModelAsync(spec))
                .setNegativeButton(android.R.string.cancel, null)
                .show();
    }

    private void deleteCustomModelAsync(@NonNull EnhanceModelSpec spec) {
        final String modelId = spec.getId();
        final String displayName = spec.localizedNameForLocale();
        IoThreadPoolExecutor.Companion.getInstance().execute(() -> {
            boolean deleted = Settings.deleteCustomImageEnhanceModel(modelId);
            SimpleHandler.getInstance().post(() -> {
                if (!isAdded()) {
                    return;
                }
                Context uiContext = getContext();
                if (uiContext == null) {
                    return;
                }
                refreshModelListPreference();
                refreshStatusSummary();
                if (deleted) {
                    Toast.makeText(
                            uiContext,
                            getString(R.string.settings_read_image_enhance_deleted, displayName),
                            Toast.LENGTH_SHORT
                    ).show();
                }
            });
        });
    }
}
