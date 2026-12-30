"""Streamlit arayüzleri için merkezi Türkçe hata ve uyarı bildirimi yardımcısı."""

from __future__ import annotations

from typing import Optional

import streamlit as st

UNEXPECTED_ERROR_TITLE = "İşlem Tamamlanamadı"
UNEXPECTED_ERROR_MSG = "İşlem sırasında beklenmeyen bir sorun oluştu."
UNEXPECTED_ERROR_SUGGESTION = "Lütfen seçimlerinizi kontrol edip tekrar deneyin."


def show_user_error_dialog(
    title: str,
    message: str,
    suggestion: Optional[str] = None,
    severity: str = "error",
) -> None:
    """
    Kullanıcıya teknik traceback yerine anlaşılır Türkçe bildirim (pop-up + inline uyarı) gösterir.
    Streamlit >= 1.34 ortamlarında @st.dialog pop-up açar; desteklemeyen/test ortamlarında
    güvenli biçimde st.error / st.warning fallback'ine düşer.
    """
    full_text = f"**{title}**\n\n{message}"
    if suggestion:
        full_text += f"\n\n**Öneri:** {suggestion}"

    if severity == "warning":
        st.warning(full_text)
    else:
        st.error(full_text)

    if hasattr(st, "toast"):
        try:
            st.toast(f"{title}: {message}")
        except Exception:
            pass

    if hasattr(st, "dialog"):
        try:
            @st.dialog(title)
            def _error_modal() -> None:
                if severity == "warning":
                    st.warning(message)
                else:
                    st.error(message)
                if suggestion:
                    st.info(f"**Ne yapabilirsiniz?** {suggestion}")
                if st.button("Tamam", type="primary", use_container_width=True):
                    st.rerun()

            _error_modal()
        except Exception:
            # Aynı rerun içinde ikinci kez dialog çağrılırsa veya ortam desteklemezse inline uyarı yeterlidir.
            pass
