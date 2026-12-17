
"""UI for batch FBX animation publishing."""

from __future__ import annotations

from collections import defaultdict
from maya import cmds
from PySide6 import QtCore, QtWidgets

from .manifest import filter_shots, refresh_manifest
from .models import (
    BatchMode,
    BatchResult,
    BatchSettings,
    BatchShot,
    ConflictResolution,
    SettingsConflict,
)
from .runner import run_batch


def show_conflict_dialog(
    conflict: SettingsConflict,
    parent=None,
) -> ConflictResolution:
    """Ask which export settings should be used."""

    dialog = QtWidgets.QMessageBox(parent)

    dialog.setWindowTitle("Export Settings Conflict")

    dialog.setIcon(
        QtWidgets.QMessageBox.Icon.Warning
    )

    dialog.setText(
        f"Shot: {conflict.shot}\n"
        f"Namespace: {conflict.namespace}"
    )

    dialog.setInformativeText(
        "\n".join(conflict.differences)
    )

    manifest_button = dialog.addButton(
        "Use Manifest",
        QtWidgets.QMessageBox.ButtonRole.AcceptRole,
    )

    scene_button = dialog.addButton(
        "Use Scene",
        QtWidgets.QMessageBox.ButtonRole.AcceptRole,
    )

    skip_button = dialog.addButton(
        "Skip Rig",
        QtWidgets.QMessageBox.ButtonRole.ActionRole,
    )

    cancel_button = dialog.addButton(
        "Cancel Batch",
        QtWidgets.QMessageBox.ButtonRole.RejectRole,
    )

    manifest_button.setEnabled(
        bool(conflict.manifest_jobs)
    )

    scene_button.setEnabled(
        bool(conflict.scene_jobs)
    )

    dialog.setDefaultButton(skip_button)
    dialog.setEscapeButton(cancel_button)

    dialog.exec()

    clicked = dialog.clickedButton()

    if clicked == manifest_button:
        return ConflictResolution.MANIFEST

    if clicked == scene_button:
        return ConflictResolution.SCENE

    if clicked == skip_button:
        return ConflictResolution.SKIP

    return ConflictResolution.CANCEL


class BatchPublisherDialog(QtWidgets.QDialog):

    SHOT_ROLE = QtCore.Qt.ItemDataRole.UserRole

    def __init__(
        self,
        shots: list[BatchShot],
        parent=None,
    ):
        super().__init__(parent)

        self.shots = shots

        self._selected: set[str] = set()

        self.setWindowTitle(
            "Lantern | Batch Animation Publisher"
        )

        self.resize(850, 700)

        self._build_ui()
        self._populate_filters()
        self._refresh_tree()
    
    def _check_unsaved_changes(self) -> bool:
        """Confirm how to handle unsaved scene changes."""

        if not cmds.file(query=True, modified=True):
            return True

        response = QtWidgets.QMessageBox.warning(
            self,
            "Unsaved Changes",
            (
                "The current Maya scene has unsaved changes.\n\n"
                "Batch publishing will open other scenes.\n"
                "Would you like to save before continuing?"
            ),
            (
                QtWidgets.QMessageBox.StandardButton.Save
                | QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel
            ),
            QtWidgets.QMessageBox.StandardButton.Cancel,
        )

        if response == QtWidgets.QMessageBox.StandardButton.Save:
            try:
                if not cmds.file(query=True, sceneName=True):
                    QtWidgets.QMessageBox.warning(
                        self,
                        "Save Required",
                        "Please save the scene to a file first.",
                    )
                    return False

                cmds.file(save=True)
                return not cmds.file(query=True, modified=True)

            except Exception as error:
                QtWidgets.QMessageBox.critical(
                    self,
                    "Save Failed",
                    str(error),
                )
                return False

        return (
            response
            == QtWidgets.QMessageBox.StandardButton.Discard
        )

    def _build_ui(self) -> None:

        layout = QtWidgets.QVBoxLayout(self)

        # Character and sequence filters.

        filters = QtWidgets.QHBoxLayout()

        self.character_filter = QtWidgets.QComboBox()
        self.sequence_filter = QtWidgets.QComboBox()

        filters.addWidget(
            QtWidgets.QLabel("Character:")
        )
        filters.addWidget(self.character_filter, 1)

        filters.addWidget(
            QtWidgets.QLabel("Sequence:")
        )
        filters.addWidget(self.sequence_filter, 1)

        layout.addLayout(filters)

        # Publishing mode.

        self.mode = QtWidgets.QComboBox()

        self.mode.addItem(
            "Verify manifest against scene",
            BatchMode.VERIFY_SETTINGS,
        )

        self.mode.addItem(
            "Manifest only (fast)",
            BatchMode.MANIFEST_ONLY,
        )

        options = QtWidgets.QHBoxLayout()

        options.addWidget(
            QtWidgets.QLabel("Mode:")
        )

        options.addWidget(self.mode, 1)

        self.overwrite = QtWidgets.QCheckBox(
            "Overwrite existing animations"
        )

        self.overwrite.setChecked(True)

        options.addWidget(self.overwrite)

        layout.addLayout(options)

        self.mode_description = QtWidgets.QLabel()
        self.mode_description.setWordWrap(True)

        layout.addWidget(self.mode_description)

        # Selection buttons.

        selection = QtWidgets.QHBoxLayout()

        selection.addWidget(
            QtWidgets.QLabel("Production shots")
        )

        selection.addStretch()

        select_all = QtWidgets.QPushButton(
            "Select All"
        )

        clear = QtWidgets.QPushButton(
            "Clear"
        )

        select_all.clicked.connect(
            lambda: self._select_visible(True)
        )

        clear.clicked.connect(
            lambda: self._select_visible(False)
        )

        selection.addWidget(select_all)
        selection.addWidget(clear)

        layout.addLayout(selection)

        # Nested sequence / shot tree.

        self.tree = QtWidgets.QTreeWidget()

        self.tree.setColumnCount(4)

        self.tree.setHeaderLabels([
            "Sequence / Shot",
            "Characters",
            "Scene",
            "Manifest",
        ])

        self.tree.setAlternatingRowColors(True)

        self.tree.header().setSectionResizeMode(
            0,
            QtWidgets.QHeaderView.ResizeMode.Stretch,
        )

        for column in range(1, 4):
            self.tree.header().setSectionResizeMode(
                column,
                QtWidgets.QHeaderView.ResizeMode.ResizeToContents,
            )

        layout.addWidget(self.tree, 1)

        self.summary = QtWidgets.QLabel()

        layout.addWidget(self.summary)

        # Batch output log.

        self.output = QtWidgets.QPlainTextEdit()

        self.output.setReadOnly(True)
        self.output.setMaximumHeight(180)

        layout.addWidget(self.output)

        # Actions.

        buttons = QtWidgets.QHBoxLayout()

        self.close_button = QtWidgets.QPushButton(
            "Close"
        )

        self.dry_run_button = QtWidgets.QPushButton(
            "Dry Run"
        )

        self.publish_button = QtWidgets.QPushButton(
            "Batch Publish"
        )

        buttons.addStretch()

        buttons.addWidget(self.close_button)
        buttons.addWidget(self.dry_run_button)
        buttons.addWidget(self.publish_button)

        layout.addLayout(buttons)

        # Signals.

        self.character_filter.currentIndexChanged.connect(
            self._refresh_tree
        )

        self.sequence_filter.currentIndexChanged.connect(
            self._refresh_tree
        )

        self.mode.currentIndexChanged.connect(
            self._refresh_tree
        )

        self.tree.itemChanged.connect(
            self._on_item_changed
        )

        self.close_button.clicked.connect(
            self.reject
        )

        self.dry_run_button.clicked.connect(
            lambda: self._run(dry_run=True)
        )

        self.publish_button.clicked.connect(
            lambda: self._run(dry_run=False)
        )

    def _populate_filters(self) -> None:

        characters = set()
        sequences = set()

        for shot in self.shots:

            characters.update(
                shot.publish_context.characters
            )

            characters.update(shot.characters)

            sequences.add(shot.sequence)

        self.character_filter.blockSignals(True)
        self.sequence_filter.blockSignals(True)

        try:
            self.character_filter.clear()
            self.sequence_filter.clear()

            self.character_filter.addItem(
                "All Characters",
                "",
            )

            self.sequence_filter.addItem(
                "All Sequences",
                "",
            )

            for character in sorted(
                characters,
                key=str.casefold,
            ):
                self.character_filter.addItem(
                    character,
                    character,
                )

            for sequence in sorted(
                sequences,
                key=str.casefold,
            ):
                self.sequence_filter.addItem(
                    sequence,
                    sequence,
                )

        finally:
            self.character_filter.blockSignals(False)
            self.sequence_filter.blockSignals(False)

    def _get_settings(self) -> BatchSettings:

        character = self.character_filter.currentData()
        sequence = self.sequence_filter.currentData()

        return BatchSettings(
            mode=self.mode.currentData(),
            characters={character} if character else set(),
            sequences={sequence} if sequence else set(),
            overwrite=self.overwrite.isChecked(),
        )

    def _visible_shots(self) -> list[BatchShot]:

        settings = self._get_settings()

        return filter_shots(
            shots=self.shots,
            characters=settings.characters,
            sequences=settings.sequences,
            manifest_only=(
                settings.mode == BatchMode.MANIFEST_ONLY
            ),
        )

    def _refresh_tree(self, *_args) -> None:

        settings = self._get_settings()

        visible = self._visible_shots()

        groups: dict[str, list[BatchShot]] = (
            defaultdict(list)
        )

        for shot in visible:
            groups[shot.sequence].append(shot)

        self.tree.blockSignals(True)

        try:
            self.tree.clear()

            for sequence, shots in groups.items():

                parent = QtWidgets.QTreeWidgetItem(
                    self.tree,
                    [sequence, "", "", ""],
                )

                parent.setFlags(
                    parent.flags()
                    | QtCore.Qt.ItemFlag.ItemIsUserCheckable
                    | QtCore.Qt.ItemFlag.ItemIsAutoTristate
                )

                parent.setCheckState(
                    0,
                    QtCore.Qt.CheckState.Unchecked,
                )

                for shot in shots:

                    if shot.has_manifest:
                        manifest_status = "Ready"
                    elif (
                        shot.export_directory
                        / "manifest.json"
                    ).exists():
                        manifest_status = "Invalid"
                    else:
                        manifest_status = "Missing"

                    item = QtWidgets.QTreeWidgetItem(
                        parent,
                        [
                            shot.name,
                            ", ".join(shot.characters)
                            or "Unknown",
                            "Ready" if shot.has_scene else "Missing",
                            manifest_status,
                        ],
                    )

                    item.setData(
                        0,
                        self.SHOT_ROLE,
                        shot.name,
                    )

                    item.setFlags(
                        item.flags()
                        | QtCore.Qt.ItemFlag.ItemIsUserCheckable
                    )

                    checked = (
                        shot.name in self._selected
                    )

                    item.setCheckState(
                        0,
                        QtCore.Qt.CheckState.Checked
                        if checked
                        else QtCore.Qt.CheckState.Unchecked,
                    )

                    if shot.scene_path is not None:
                        item.setToolTip(
                            2,
                            str(shot.scene_path),
                        )

                    if shot.manifest_error:
                        item.setToolTip(
                            3,
                            shot.manifest_error,
                        )

                parent.setExpanded(True)

        finally:
            self.tree.blockSignals(False)

        if settings.mode == BatchMode.MANIFEST_ONLY:

            candidates = filter_shots(
                shots=self.shots,
                sequences=settings.sequences,
                manifest_only=False,
            )

            missing_manifests = sum(
                not shot.has_manifest
                for shot in candidates
            )

            self.mode_description.setText(
                "Only shots with matching published "
                "manifest entries will be opened. "
                f"{missing_manifests} shots have missing "
                "or invalid manifests."
            )

        else:

            self.mode_description.setText(
                "Inspect saved scenes and compare their "
                "settings against published manifests. "
                "Scenes without matching manifest entries "
                "remain eligible for inspection."
            )

        self._update_summary()

    def _on_item_changed(
        self,
        item: QtWidgets.QTreeWidgetItem,
        column: int,
    ) -> None:

        if column != 0:
            return

        name = item.data(
            0,
            self.SHOT_ROLE,
        )

        if name is None:
            return

        if (
            item.checkState(0)
            == QtCore.Qt.CheckState.Checked
        ):
            self._selected.add(name)

        else:
            self._selected.discard(name)

        self._update_summary()

    def _select_visible(
        self,
        checked: bool,
    ) -> None:

        names = {
            shot.name
            for shot in self._visible_shots()
        }

        if checked:
            self._selected.update(names)
        else:
            self._selected.difference_update(names)

        self._refresh_tree()

    def _get_selected_shots(self) -> list[BatchShot]:

        return [
            shot
            for shot in self._visible_shots()
            if shot.name in self._selected
        ]

    def _update_summary(self) -> None:

        selected = self._get_selected_shots()
        settings = self._get_settings()

        count = 0

        for shot in selected:

            if shot.manifest is None:
                continue

            for animation in shot.manifest.animations:

                if (
                    not settings.characters
                    or animation.character in settings.characters
                ):
                    count += 1

        self.summary.setText(
            f"{len(selected)} shots selected | "
            f"{count} published animations available"
        )

        enabled = bool(selected)

        self.publish_button.setEnabled(enabled)
        self.dry_run_button.setEnabled(enabled)

    
    def _append_output(self, message: str) -> None:
        self.output.appendPlainText(message)

    def _report_results(
        self,
        results: list[BatchResult],
        dry_run: bool,
    ) -> None:

        successful = 0
        skipped = 0
        failed = 0
        animations = 0

        for result in results:

            if result.skipped:

                skipped += 1

                self._append_output(
                    f"[SKIPPED] {result.shot}: "
                    f"{result.error or 'No selected jobs'}"
                )

                continue

            if result.error:

                failed += 1

                self._append_output(
                    f"[FAILED] {result.shot}: "
                    f"{result.error}"
                )

                continue

            successful += 1

            paths = (
                result.planned
                if dry_run
                else result.exported
            )

            animations += len(paths)

            status = "DRY RUN" if dry_run else "OK"

            self._append_output(
                f"[{status}] {result.shot}: "
                f"{len(paths)} animations"
            )

            for path in paths:
                self._append_output(
                    f"    {path.name}"
                )

        self._append_output(
            "\n"
            f"Successful shots: {successful}\n"
            f"Skipped shots: {skipped}\n"
            f"Failed shots: {failed}\n"
            f"Animations: {animations}"
        )

    def _run(self, dry_run: bool) -> None:

        shots = self._get_selected_shots()

        if not shots:
            return

        settings = self._get_settings()

        if not dry_run:

            response = QtWidgets.QMessageBox.question(
                self,
                "Confirm Batch Publish",
                (
                    f"Publish {len(shots)} selected shots?\n\n"
                    "The batch will open Maya scenes in "
                    "the current session.\n\n"
                    "Source Maya scenes will not be saved."
                ),
                (
                    QtWidgets.QMessageBox.StandardButton.Yes
                    | QtWidgets.QMessageBox.StandardButton.No
                ),
                QtWidgets.QMessageBox.StandardButton.No,
            )

            if (
                response
                != QtWidgets.QMessageBox.StandardButton.Yes
            ):
                return
        
        if not self._check_unsaved_changes():
            return

        self.output.clear()

        self._append_output(
            "Starting dry run..."
            if dry_run
            else "Starting batch publish..."
        )

        progress = QtWidgets.QProgressDialog(
            "Preparing batch...",
            "Cancel",
            0,
            len(shots),
            self,
        )

        progress.setWindowTitle(
            "Batch Animation Publisher"
        )

        progress.setWindowModality(
            QtCore.Qt.WindowModality.ApplicationModal
        )

        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)

        progress.setValue(0)
        progress.show()

        self.publish_button.setEnabled(False)
        self.dry_run_button.setEnabled(False)

        def on_progress(
            index: int,
            total: int,
            name: str,
        ) -> None:

            progress.setMaximum(total)

            progress.setLabelText(
                f"[{index}/{total}] {name}"
            )

            progress.setValue(index)
        
    def _append_output(self, message: str) -> None:
        self.output.appendPlainText(message)

    def _report_results(
        self,
        results: list[BatchResult],
        dry_run: bool,
    ) -> None:

        successful = 0
        skipped = 0
        failed = 0
        animations = 0

        for result in results:

            if result.skipped:

                skipped += 1

                self._append_output(
                    f"[SKIPPED] {result.shot}: "
                    f"{result.error or 'No selected jobs'}"
                )

                continue

            if result.error:

                failed += 1

                self._append_output(
                    f"[FAILED] {result.shot}: "
                    f"{result.error}"
                )

                continue

            successful += 1

            paths = (
                result.planned
                if dry_run
                else result.exported
            )

            animations += len(paths)

            status = "DRY RUN" if dry_run else "OK"

            self._append_output(
                f"[{status}] {result.shot}: "
                f"{len(paths)} animations"
            )

            for path in paths:
                self._append_output(
                    f"    {path.name}"
                )

        self._append_output(
            "\n"
            f"Successful shots: {successful}\n"
            f"Skipped shots: {skipped}\n"
            f"Failed shots: {failed}\n"
            f"Animations: {animations}"
        )

    def _run(self, dry_run: bool) -> None:

        shots = self._get_selected_shots()

        if not shots:
            return

        settings = self._get_settings()

        if not dry_run:

            response = QtWidgets.QMessageBox.question(
                self,
                "Confirm Batch Publish",
                (
                    f"Publish {len(shots)} selected shots?\n\n"
                    "The batch will open Maya scenes in "
                    "the current session.\n\n"
                    "Source Maya scenes will not be saved."
                ),
                (
                    QtWidgets.QMessageBox.StandardButton.Yes
                    | QtWidgets.QMessageBox.StandardButton.No
                ),
                QtWidgets.QMessageBox.StandardButton.No,
            )

            if (
                response
                != QtWidgets.QMessageBox.StandardButton.Yes
            ):
                return

        self.output.clear()

        self._append_output(
            "Starting dry run..."
            if dry_run
            else "Starting batch publish..."
        )

        progress = QtWidgets.QProgressDialog(
            "Preparing batch...",
            "Cancel",
            0,
            len(shots),
            self,
        )

        progress.setWindowTitle(
            "Batch Animation Publisher"
        )

        progress.setWindowModality(
            QtCore.Qt.WindowModality.ApplicationModal
        )

        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)

        progress.setValue(0)
        progress.show()

        self.publish_button.setEnabled(False)
        self.dry_run_button.setEnabled(False)

        def on_progress(
            index: int,
            total: int,
            name: str,
        ) -> None:

            progress.setMaximum(total)

            progress.setLabelText(
                f"[{index}/{total}] {name}"
            )

            progress.setValue(index)

            QtWidgets.QApplication.processEvents()

        def resolve_conflict(
            conflict: SettingsConflict,
        ) -> ConflictResolution:

            return show_conflict_dialog(
                conflict,
                parent=progress,
            )

        try:

            results = run_batch(
                shots=shots,
                settings=settings,
                resolve_conflict=resolve_conflict,
                on_progress=on_progress,
                is_cancelled=progress.wasCanceled,
                dry_run=dry_run,
                allow_unsaved=True,
            )

            self._report_results(
                results,
                dry_run=dry_run,
            )

            if len(results) < len(shots):
                self._append_output(
                    "\nBatch stopped before all shots "
                    "were processed."
                )

        except Exception as error:

            self._append_output(
                f"[ERROR] {error}"
            )

            QtWidgets.QMessageBox.critical(
                self,
                "Batch Publish Failed",
                str(error),
            )

        finally:
            progress.close()

            for shot in shots:
                refresh_manifest(shot)

            self._refresh_tree()

            QtWidgets.QApplication.processEvents()

        def resolve_conflict(
            conflict: SettingsConflict,
        ) -> ConflictResolution:

            return show_conflict_dialog(
                conflict,
                parent=progress,
            )

        try:

            results = run_batch(
                shots=shots,
                settings=settings,
                resolve_conflict=resolve_conflict,
                on_progress=on_progress,
                is_cancelled=progress.wasCanceled,
                dry_run=dry_run,
            )

            self._report_results(
                results,
                dry_run=dry_run,
            )

            if len(results) < len(shots):
                self._append_output(
                    "\nBatch stopped before all shots "
                    "were processed."
                )

        except Exception as error:

            self._append_output(
                f"[ERROR] {error}"
            )

            QtWidgets.QMessageBox.critical(
                self,
                "Batch Publish Failed",
                str(error),
            )

        finally:

            progress.close()

            self._refresh_tree()



def show(
    shots: list[BatchShot],
    parent=None,
) -> BatchPublisherDialog:
    """Open the batch animation publisher."""

    dialog = BatchPublisherDialog(
        shots=shots,
        parent=parent,
    )

    dialog.exec()

    return dialog