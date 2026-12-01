// Strings of the "pro" interface (2026-12-01). Marathi, Gujarati and Hindi wording still needs a native-speaker review.
(() => {
  const add = {
    hi: {
      'Auto-speak': 'स्वतः बोलें', 'Access settings': 'चुनने के तरीके (स्विच, ठहराव)', 'Accessibility': 'सुगम्यता', 'Interface': 'इंटरफ़ेस',
      'New layout': 'नया लेआउट', 'Classic layout': 'पुराना लेआउट',
      'You can go back to the previous layout at any time (Ctrl+Alt+U).': 'आप कभी भी पिछले लेआउट पर लौट सकते हैं (Ctrl+Alt+U)।'
    },
    mr: {
      'Auto-speak': 'आपोआप बोला', 'Access settings': 'निवडण्याच्या पद्धती (स्विच, थांबा)', 'Accessibility': 'सुलभता', 'Interface': 'इंटरफेस',
      'New layout': 'नवीन मांडणी', 'Classic layout': 'जुनी मांडणी',
      'You can go back to the previous layout at any time (Ctrl+Alt+U).': 'तुम्ही केव्हाही मागील मांडणीवर परत जाऊ शकता (Ctrl+Alt+U).'
    },
    gu: {
      'Auto-speak': 'આપમેળે બોલો', 'Access settings': 'પસંદ કરવાની રીત (સ્વિચ, થોભો)', 'Accessibility': 'સુલભતા', 'Interface': 'ઇન્ટરફેસ',
      'New layout': 'નવું લેઆઉટ', 'Classic layout': 'જૂનું લેઆઉટ',
      'You can go back to the previous layout at any time (Ctrl+Alt+U).': 'તમે ગમે ત્યારે પાછલા લેઆઉટ પર પાછા જઈ શકો છો (Ctrl+Alt+U).'
    }
  };
  const table = window.AAC_UI_TRANSLATIONS || (window.AAC_UI_TRANSLATIONS = {});
  for (const lang of Object.keys(add)) table[lang] = Object.assign(table[lang] || {}, add[lang]);
})();
